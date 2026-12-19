"""`pdb-topology compare` - compare the topology of several structures.

Inputs are given positionally, like diff(1): individual files, folders, or a
mixture. Every property is reported separately; no combined score is imposed,
so you can select or weight properties yourself from the JSON.
"""
import argparse
import contextlib
import io
import json
from fnmatch import fnmatch
from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn

from .compare import compare_features, compare_set
from .topology_features import extract_features

STRUCTURE_SUFFIXES = ('.pdb', '.ent', '.cif', '.mmcif')


def collect_paths(inputs, pattern=None):
    """Expand folders to the structure files inside them, keeping the given order."""
    found = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            found.extend(sorted(p for p in path.iterdir()
                                if p.suffix.lower() in STRUCTURE_SUFFIXES))
        else:
            found.append(path)
    if pattern:
        found = [p for p in found if fnmatch(p.name, pattern)]
    seen, unique = set(), []
    for p in found:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog='pdb-topology compare',
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  pdb-topology compare design.cif model.cif
  pdb-topology compare designs/ --json result.json
  pdb-topology compare designs/ --pattern '*nano*' --json nanobodies.json
  pdb-topology compare designs/ --reference design.cif
""")
    parser.add_argument('inputs', nargs='+', metavar='FILE_OR_DIR',
                        help='structure files, or folders containing them')
    parser.add_argument('--pattern', '--include', dest='pattern', metavar='GLOB',
                        help="only use files whose name matches this glob, e.g. '*nano*'")
    parser.add_argument('--reference', metavar='FILE',
                        help='compare every structure against this one instead of all-vs-all')
    parser.add_argument('--chain', help='chain to use (default: first chain of each file)')
    parser.add_argument('--json', metavar='FILE', help='write the full result as JSON')
    parser.add_argument('--png', metavar='FILE',
                        help='write a stacked comparison diagram (exactly two structures)')
    parser.add_argument('--cache', metavar='FILE',
                        help='store extracted features here and reuse them on later runs')
    parser.add_argument('--quiet', action='store_true', help='suppress the printed summary')
    args = parser.parse_args(argv)

    paths = collect_paths(args.inputs, args.pattern)
    if args.reference:
        reference = Path(args.reference)
        if reference not in paths:
            paths.insert(0, reference)
    if len(paths) < 2:
        parser.error(f'need at least two structures to compare, found {len(paths)}')

    cache_path = Path(args.cache) if args.cache else None
    cache = json.loads(cache_path.read_text()) if cache_path and cache_path.exists() else {}

    features = {}
    console = Console(stderr=True)
    columns = (TextColumn('[progress.description]{task.description}'), BarColumn(),
               MofNCompleteColumn(), TimeRemainingColumn())
    with Progress(*columns, console=console, transient=False) as progress:
        task = progress.add_task('reading structures', total=len(paths))
        for path in paths:
            key = str(path)
            if key in cache:
                features[path.stem] = cache[key]
            else:
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        features[path.stem] = cache[key] = extract_features(path, args.chain)
                except Exception as exc:
                    console.print(f'skipped {path.name}: {exc}')
            progress.advance(task)
    if cache_path:
        cache_path.write_text(json.dumps(cache))
    if len(features) < 2:
        parser.error(f'need at least two usable structures, got {len(features)}')

    if args.reference:
        name = Path(args.reference).stem
        if name not in features:
            parser.error(f'reference {args.reference} could not be read')
        result = {'reference': name, 'property_descriptions': None, 'comparisons': {}}
        for other in sorted(k for k in features if k != name):
            one = compare_features(features[name], features[other])
            result['property_descriptions'] = one['property_descriptions']
            result['comparisons'][other] = {'properties': one['properties'],
                                            'alignment': one['alignment'],
                                            'differences': one['differences']}
    else:
        result = compare_set(features)

    if args.png:
        if len(features) != 2:
            parser.error(f'--png needs exactly two structures, got {len(features)}; '
                         're-run with the two files you want to look at')
        from .compare_figure import draw_comparison
        (name_a, feat_a), (name_b, feat_b) = sorted(features.items())
        pair = compare_features(feat_a, feat_b)
        draw_comparison(name_a, feat_a, name_b, feat_b, pair, args.png)
        print(f'✓ Comparison diagram saved to: {args.png}')

    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1))
        print(f'✓ Comparison written to: {args.json}')

    if not args.quiet:
        _print_summary(result, len(features))
    return 0


def _print_summary(result, n_structures):
    if 'reference' in result:
        print(f"\n{n_structures - 1} structures compared against {result['reference']}\n")
        properties = sorted(result['property_descriptions'])
        print(f"{'structure':28} " + ' '.join(f'{p[:11]:>11}' for p in properties))
        for name, entry in sorted(result['comparisons'].items()):
            print(f'{name:28} ' + ' '.join(f"{entry['properties'][p]:11.3f}" for p in properties))
        return

    names, matrices = result['names'], result['matrices']
    n = len(names)
    print(f'\n{n} structures, {n * (n - 1) // 2} pairs\n')
    print(f"{'property':22} {'pairs differing':>16} {'max':>8} {'mean':>8}")
    for prop in sorted(matrices):
        values = [matrices[prop][i][j] for i in range(n) for j in range(i + 1, n)]
        print(f'  {prop:20} {sum(v > 0 for v in values):7}/{len(values):<8} '
              f'{max(values):8.3f} {sum(values) / len(values):8.3f}')
    print('\n0 = identical, 1 = completely different. '
          'Properties are reported separately; use the JSON to choose or combine them.')
