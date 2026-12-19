"""Benchmark the diagram layout rules on natural (CATH) and designed (RBX1) proteins.

Per diagram, measured on the drawn layout (TopologyVisualizer.elements):
  sheet_order   - every sheet of >= 3 strands is drawn left-to-right in DSSP sheet
                  order (or its mirror; any rotation for a closed barrel)
  directions    - within a sheet, strands point the same way exactly when DSSP
                  says they are parallel
  same_end      - links inside a row that join top-top / bottom-bottom; links
                  between two consecutive strands DSSP pairs as parallel
                  (crossovers, cannot join the same end) are counted apart
  fewest        - the fewest same-row links that cannot join the same ends with
                  any choice of sheet signs and helix orientations (helices may
                  lie flat), and the fewest flat helices that reach it
                  (exhaustive over sheet signs, dynamic programming over the
                  chain; not computed above 10 sheets)
  flat          - helices drawn lying flat
  conflicts     - for each opposite-end link in a row: are the nearest sheet
                  strands around it in one sheet or two, and is there a helix
                  between them
  crossings     - crossing pairs of links between domain rows
  overlap / cut - domain boxes overlapping; elements or boxes outside the axes
  seconds       - time to lay out and draw the PNG

Sets:
  CATH   - both 100-chain samples (seeds 42 and 7, 25 chains per domain count),
           drawn without domains and with the CATH domain boundaries (author
           numbering, cath-domain-boundaries.txt), so layout is scored apart
           from domain detection
  RBX1   - the 318 ESMFold models of the RBX1 design competition, drawn without
           domains and with the default conductance domains (as the CLI does)

Run: docker compose run --rm -e PYTHONPATH=/work/scripts \
       --entrypoint python pdb-topology scripts/eval_layout.py          (~15 min on 12 cores)
Writes test_data/experiments/eval_layout.json and prints the summary.
"""
import contextlib
from collections import Counter
import io
import itertools
import json
import statistics
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mpatches

from eval_conductance import read_cath_domains
from pdb_topology.cli import parse_manual_domains
from pdb_topology.conductance_domains import find_domains
from pdb_topology.parser import ProteinStructure
from pdb_topology.sheets import compute_sheets
from pdb_topology.visualizer import TopologyVisualizer

CATH_SAMPLES = ['test_data/benchmark_cath/benchmark.json', 'test_data/benchmark_cath_s7/benchmark.json']
DESIGNS = 'test_data/designs_rbx1/designs.json'
OUT = Path('test_data/experiments/eval_layout.json')

STATES = {'up': (-1, 1), 'down': (1, -1), 'flat_top': (1, 1), 'flat_bottom': (-1, -1)}


def manual_string(domains):
    """--manual-domains string from [[(start, end), ...], ...]."""
    return ','.join(f"D{k + 1}:{s}-{e}" for k, segs in enumerate(domains) for s, e in segs)


def ends(e):
    """(entry side, exit side) of a drawn element, +1 top / -1 bottom."""
    if e.get('flat'):
        return e['side'], e['side']
    return -e['orientation'], e['orientation']


def is_sheet_order(drawn, order, closed):
    linear = [order[k:] + order[:k] for k in range(len(order))] if closed else [order]
    return any(drawn == o or drawn == o[::-1] for o in linear)


def fewest(el, row, sheets, direction, crossover):
    """(fewest same-row links joining opposite ends, fewest flat helices for that)."""
    if len(sheets) > 10:
        return None
    sheet_of = {s: k for k, (order, _) in enumerate(sheets) for s in order}
    n, best = len(el), None
    for signs in itertools.product((1, -1), repeat=len(sheets)):
        def options(i):
            if i in sheet_of:
                return ['up' if signs[sheet_of[i]] * direction.get(i, 1) > 0 else 'down']
            return list(STATES) if el[i]['ss'].ss_type == 'H' else ['up', 'down']

        cost = {s: (0, int(s.startswith('flat'))) for s in options(0)}
        for i in range(1, n):
            checked = row[i - 1] == row[i] and (i - 1, i) not in crossover
            cost = {s: min((bad + int(checked and STATES[p][1] != STATES[s][0]),
                            flats + int(s.startswith('flat')))
                           for p, (bad, flats) in cost.items())
                    for s in options(i)}
        r = min(cost.values())
        best = r if best is None or r < best else best
    return best


def conflict(i, el, row, sheets):
    """Context of the opposite-end link i -> i+1: the nearest sheet strands before
    and after it in its row, and what lies between them."""
    sheet_of = {s: k for k, (order, _) in enumerate(sheets) for s in order}
    lo = i
    while lo >= 0 and row[lo] == row[i] and lo not in sheet_of:
        lo -= 1
    hi = i + 1
    while hi < len(el) and row[hi] == row[i] and hi not in sheet_of:
        hi += 1
    if lo < 0 or row[lo] != row[i] or hi >= len(el) or row[hi] != row[i]:
        return 'row end'
    between = [el[k]['ss'].ss_type for k in range(lo + 1, hi)]
    kind = 'same sheet' if sheet_of[lo] == sheet_of[hi] else 'two sheets'
    return f"{kind}, {'no helix between' if 'H' not in between else 'helix between'}"


def measure(job):
    """Draw one structure and score its layout; job = (set, mode, id, file, chain, domains)."""
    name, mode, ident, path, chain, domains = job
    row = {'set': name, 'mode': mode, 'id': ident}
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            protein = ProteinStructure(path, detect_domains=False)
            chain = chain or protein.get_chains()[0]
            ss = [s for s in protein.get_secondary_structures(chain) if s.ss_type in ('H', 'E')]
            if not ss:
                row['skipped'] = 'no helix or strand'
                return row
            if mode == 'conductance':
                result = find_domains(protein.structure, chain, protein.get_secondary_structures(chain))
                domains = [d['ranges'] for d in result['domains']]
            with_domains = bool(domains) and len(domains) > 1
            if with_domains:
                protein.domains = parse_manual_domains(manual_string(domains), chain)
            viz = TopologyVisualizer(protein)
            start = time.perf_counter()
            with tempfile.TemporaryDirectory() as tmp:
                viz.create_diagram(Path(tmp) / 'out.png', chain=chain, show_domains=with_domains)
            row['seconds'] = time.perf_counter() - start
            model = compute_sheets(protein.structure, chain, ss, dssp=protein.dssp_classic())
            sheets, direction = viz._sheet_model(ss, chain)

        el = {e['seq_idx']: e for e in viz.elements.values()}
        row_of = {i: e['y'] for i, e in el.items()}
        row['n_elements'] = len(el)
        row['n_domains'] = len(domains) if with_domains else 1
        row['n_sheets'] = len(sheets)

        big = [(o, c) for o, c in sheets if len(o) >= 3]
        row['sheets_checked'] = len(big)
        row['sheets_in_order'] = sum(is_sheet_order(sorted(o, key=lambda i: el[i]['x']), o, c) for o, c in big)
        row['sheets_direction_ok'] = sum(
            len({el[i]['orientation'] * direction.get(i, 1) for i in o}) == 1 for o, _ in sheets)

        crossover = {(p.i, p.j) for p in model.pairs if p.orientation == 'parallel' and p.j == p.i + 1}
        same_row = [i for i in range(len(el) - 1) if row_of[i] == row_of[i + 1]]
        row['row_links'] = sum(1 for i in same_row if (i, i + 1) not in crossover)
        row['row_links_same_end'] = sum(1 for i in same_row if (i, i + 1) not in crossover
                                        and ends(el[i])[1] == ends(el[i + 1])[0])
        row['crossovers'] = sum(1 for i in same_row if (i, i + 1) in crossover)
        row['conflicts'] = [conflict(i, el, row_of, sheets) for i in same_row
                            if (i, i + 1) not in crossover and ends(el[i])[1] != ends(el[i + 1])[0]]

        row['n_helices'] = sum(e['ss'].ss_type == 'H' for e in el.values())
        row['flat'] = sum(bool(e.get('flat')) for e in el.values())
        row['fewest_bad'], row['fewest_flat'] = fewest(el, row_of, sheets, direction, crossover) or (None, None)

        row['domain_links'] = sum(viz._group_of[i] != viz._group_of[i + 1] for i in range(len(el) - 1))
        row['crossings'] = viz._domain_link_score()[0] if row['domain_links'] > 1 else 0

        boxes = [(b.get_x(), b.get_y(), b.get_x() + b.get_width(), b.get_y() + b.get_height())
                 for b in viz.ax.patches if isinstance(b, mpatches.Rectangle) and b.get_linestyle() == '--']
        row['box_overlaps'] = sum(min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])
                                  for k, a in enumerate(boxes) for b in boxes[k + 1:])
        x0, x1 = viz.ax.get_xlim()
        y0, y1 = viz.ax.get_ylim()
        half_w = lambda e: (e.get('flat_length', e['width']) if e.get('flat') else e['width']) / 2
        row['cut_off'] = sum(not (x0 <= e['x'] - half_w(e) and e['x'] + half_w(e) <= x1
                                  and y0 <= e['y'] - e['height'] / 2 and e['y'] + e['height'] / 2 <= y1)
                             for e in el.values() if not e.get('flat'))
        row['cut_off'] += sum(not (x0 <= a and c <= x1 and y0 <= b and d <= y1) for a, b, c, d in boxes)
    except Exception as exc:
        row['error'] = f"{type(exc).__name__}: {exc}"
        row['trace'] = traceback.format_exc(limit=3)
    return row


def jobs():
    for path in CATH_SAMPLES:
        entries = json.load(open(path))['chains']
        cath = read_cath_domains({e['pdb_id'].lower() + e['chain'] for e in entries})
        for e in entries:
            ident = e['pdb_id'] + e['chain']
            yield ('CATH', 'no domains', ident, e['file'], e['chain'], None)
            yield ('CATH', 'CATH domains', ident, e['file'], e['chain'],
                   cath[e['pdb_id'].lower() + e['chain']])
    for d in json.load(open(DESIGNS))['designs']:
        yield ('RBX1', 'no domains', d['id'], d['file'], None, None)
        yield ('RBX1', 'conductance', d['id'], d['file'], None, None)


def pct(a, b):
    return f"{a}/{b} ({a / b:.1%})" if b else '-'


def summary(rows):
    sets = {}
    for r in rows:
        sets.setdefault((r['set'], r['mode']), []).append(r)
    for (name, mode), group in sets.items():
        ok = [r for r in group if 'error' not in r and 'skipped' not in r]
        errors = [r for r in group if 'error' in r]
        skipped = [r for r in group if 'skipped' in r]
        multi = [r for r in ok if r['n_domains'] > 1]
        known = [r for r in ok if r['fewest_bad'] is not None]
        print(f"\n== {name}, {mode}: {len(ok)} drawn, {len(skipped)} skipped (nothing to draw), "
              f"{len(errors)} errors")
        for r in errors:
            print(f"   ERROR {r['id']}: {r['error']}")
        print(f"  sheets (>=3 strands) in DSSP order   {pct(sum(r['sheets_in_order'] for r in ok), sum(r['sheets_checked'] for r in ok))}")
        print(f"  sheets with DSSP directions          {pct(sum(r['sheets_direction_ok'] for r in ok), sum(r['n_sheets'] for r in ok))}")
        print(f"  row links joining the same ends      {pct(sum(r['row_links_same_end'] for r in ok), sum(r['row_links'] for r in ok))}"
              f"   diagrams with all: {pct(sum(r['row_links_same_end'] == r['row_links'] for r in ok), len(ok))}")
        print(f"  parallel crossovers (exempt)         {sum(r['crossovers'] for r in ok)} links in "
              f"{sum(r['crossovers'] > 0 for r in ok)} diagrams")
        print(f"  helices drawn flat                   {pct(sum(r['flat'] for r in ok), sum(r['n_helices'] for r in ok))}"
              f"   diagrams with any: {sum(r['flat'] > 0 for r in ok)}")
        bad = lambda r: r['row_links'] - r['row_links_same_end']
        print(f"  opposite-end row links = fewest      {pct(sum(bad(r) == r['fewest_bad'] for r in known), len(known))}"
              f"   unavoidable in {sum(r['fewest_bad'] > 0 for r in known)} diagrams"
              f"   (not computed, > 10 sheets: {len(ok) - len(known)})")
        at_min = [r for r in known if bad(r) == r['fewest_bad']]
        print(f"  flat helices = fewest for that       {pct(sum(r['flat'] == r['fewest_flat'] for r in at_min), len(at_min))}")
        kinds = Counter(c for r in ok for c in r.get('conflicts', []))
        if kinds:
            print('  where the opposite-end links are:   ' + '; '.join(f"{k}: {n}" for k, n in kinds.most_common()))
        if multi:
            crossing = [r['crossings'] for r in multi]
            print(f"  multi-domain diagrams                {len(multi)}; domain links crossing: none in "
                  f"{pct(sum(c == 0 for c in crossing), len(multi))}, median {statistics.median(crossing)}, max {max(crossing)}")
        print(f"  overlapping domain boxes             {sum(r['box_overlaps'] for r in ok)} in {sum(r['box_overlaps'] > 0 for r in ok)} diagrams")
        print(f"  elements/boxes cut off               {sum(r['cut_off'] for r in ok)} in {sum(r['cut_off'] > 0 for r in ok)} diagrams")
        if ok:
            secs = sorted(r['seconds'] for r in ok)
            print(f"  seconds per diagram                  median {statistics.median(secs):.2f}, max {secs[-1]:.1f}")


def main():
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(measure, jobs(), chunksize=2))
    OUT.write_text(json.dumps(rows, indent=1, default=str))
    summary(rows)


if __name__ == '__main__':
    main()
