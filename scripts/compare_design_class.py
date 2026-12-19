"""Within-class topology comparison of design-competition structures.

Designers know which class they designed, so comparison is done within a class.
Writes the full all-vs-all result (one matrix per property) as JSON and prints
a summary plus the designs whose topology deviates from the rest.

Run: docker compose run --rm --entrypoint python pdb-topology \
       scripts/compare_design_class.py --class Nanobody
"""
import argparse
import contextlib
import io
import json
import statistics
from pathlib import Path

from pdb_topology.compare import compare_features, compare_set
from pdb_topology.topology_features import extract_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--designs', type=Path, default=Path('test_data/designs_rbx1/designs.json'))
    ap.add_argument('--class', dest='cls', required=True, help='design class, e.g. Nanobody')
    ap.add_argument('--out', type=Path, default=Path('test_data/experiments'))
    ap.add_argument('--property', default='strand_pairing',
                    help='property used to rank deviating designs (default strand_pairing)')
    args = ap.parse_args()

    meta = {d['id']: d for d in json.load(args.designs.open())['designs']}
    chosen = [d for d in meta.values() if d.get('design_class') == args.cls and d.get('file')]
    features = {}
    for d in chosen:
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                features[d['id']] = extract_features(d['file'])
        except Exception as exc:
            print(f"  skipped {d['id']}: {type(exc).__name__}: {exc}")
    if len(features) < 2:
        raise SystemExit(f'need at least 2 usable designs of class {args.cls}')

    result = compare_set(features)
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / f'compare_{args.cls.lower()}.json'
    out_file.write_text(json.dumps(result))

    names, matrices = result['names'], result['matrices']
    n = len(names)
    print(f'{args.cls}: {n} designs, {n * (n - 1) // 2} pairs -> {out_file}\n')
    print(f"{'property':22} {'pairs differing':>16} {'max':>7} {'mean':>7}")
    for prop in sorted(matrices):
        vals = [matrices[prop][i][j] for i in range(n) for j in range(i + 1, n)]
        print(f'  {prop:20} {sum(v > 0 for v in vals):7}/{len(vals):<8} '
              f'{max(vals):7.3f} {sum(vals) / len(vals):7.3f}')

    rank = {names[i]: sum(matrices[args.property][i]) / (n - 1) for i in range(n)}
    baseline = statistics.median(rank.values())
    deviating = [x for x in names if rank[x] > baseline * 2 and rank[x] > 0]
    print(f'\ndesigns deviating in {args.property} (median {baseline:.3f}):')
    if not deviating:
        print('  none; all designs share this property')
    reference = min(names, key=lambda x: rank[x])
    for x in sorted(deviating, key=lambda x: -rank[x]):
        plddt = meta[x].get('plddt')
        print(f"  {x:24} {args.property}={rank[x]:.3f}  pLDDT={plddt:.0f}" if plddt is not None
              else f'  {x:24} {args.property}={rank[x]:.3f}')
        for line in compare_features(features[reference], features[x])['differences'][:4]:
            print(f'      - {line}')
    others = [meta[x]['plddt'] for x in names if x not in deviating and meta[x].get('plddt')]
    if deviating and others:
        dev = [meta[x]['plddt'] for x in deviating if meta[x].get('plddt')]
        print(f'\n  pLDDT: deviating median {statistics.median(dev):.1f} '
              f'vs others {statistics.median(others):.1f}')


if __name__ == '__main__':
    main()
