"""Benchmark conductance-based domain splitting against CATH (both 100-chain samples).

Truth: CATH domain boundaries in PDB (author) numbering,
test_data/cath/cath-domain-boundaries.txt (CathDomall format, see README there).
The threshold is chosen on sample 1 (seed 42) and reported on sample 2 (seed 7),
so the reported numbers are not fitted to the chains they are scored on.

Scores:
  count     - predicted number of domains equals CATH (4 means "4 or more")
  boundary  - for multi-domain chains, recall / precision of CATH boundaries
              within +-BOUNDARY_TOLERANCE residues
Baselines: count = round(length / 120); boundaries = equal-length pieces.

Run: docker compose run --rm --entrypoint python pdb-topology scripts/eval_conductance.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from pdb_topology.conductance_domains import residue_contacts, split_by_conductance
from pdb_topology.parser import load_structure

SAMPLES = {'tune (seed 42)': 'test_data/benchmark_cath/benchmark.json',
           'test (seed 7)': 'test_data/benchmark_cath_s7/benchmark.json'}
THRESHOLDS = (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20)
MIN_SIZE = 40
BOUNDARY_TOLERANCE = 20
BASELINE_RESIDUES_PER_DOMAIN = 120


def read_cath_domains(chain_ids):
    """chain id (e.g. '1cb8A') -> list of domains, each a list of (start, end) PDB numbers."""
    path = Path('test_data/cath/cath-domain-boundaries.txt')
    if not path.exists():
        sys.exit(f'{path} not found. Download the CATH data first, see test_data/cath/SOURCE.md')
    out = {}
    for line in open(path):
        if line.startswith('#') or line[:5] not in chain_ids:
            continue
        tok = line.split()
        n_dom = int(tok[1][1:])
        pos, domains = 3, []
        for _ in range(n_dom):
            n_seg = int(tok[pos])
            pos += 1
            segs = []
            for _ in range(n_seg):
                segs.append((int(tok[pos + 1]), int(tok[pos + 4])))
                pos += 6
            domains.append(segs)
        out[line[:5]] = domains
    return out


def truth_labels(residues, domains):
    label = np.full(len(residues), -1)
    for d, segs in enumerate(domains):
        for n, r in enumerate(residues):
            if any(s <= r.id[1] <= e for s, e in segs):
                label[n] = d
    return label


def boundaries(label):
    """Positions where the domain label changes between consecutive labelled residues."""
    known = [n for n in range(len(label)) if label[n] >= 0]
    return [b for a, b in zip(known, known[1:]) if label[a] != label[b]]


def match(true_b, pred_b):
    near = lambda x, ys: any(abs(x - y) <= BOUNDARY_TOLERANCE for y in ys)
    recall = sum(near(t, pred_b) for t in true_b) / len(true_b) if true_b else None
    precision = sum(near(p, true_b) for p in pred_b) / len(pred_b) if pred_b else None
    return recall, precision


def predict_labels(n, domains):
    label = np.full(n, -1)
    for d, dom in enumerate(domains):
        label[dom['residues']] = d
    return label


def evaluate(entry, cath):
    structure = load_structure(entry['file'])
    residues, a = residue_contacts(structure, entry['chain'])
    domains = cath[entry['pdb_id'].lower() + entry['chain']]
    truth = truth_labels(residues, domains)
    row = {'pdb': entry['pdb_id'], 'chain': entry['chain'], 'n': len(residues),
           'truth': len(domains), 'true_boundaries': boundaries(truth), 'pred': {}}
    for t in THRESHOLDS:
        split = split_by_conductance(a, threshold=t, min_size=MIN_SIZE)
        row['pred'][t] = {'count': len(split),
                          'boundaries': boundaries(predict_labels(len(residues), split)),
                          'cuts': sorted({d['conductance'] for d in split if d['conductance'] is not None})}
    k = max(1, round(len(residues) / BASELINE_RESIDUES_PER_DOMAIN))
    row['baseline'] = {'count': k, 'boundaries': [round(len(residues) * i / k) for i in range(1, k)]}
    return row


def capped(k):
    return min(k, 4)


def score(rows, get):
    per_bin = defaultdict(lambda: [0, 0])
    recalls, precisions = [], []
    for r in rows:
        p = get(r)
        b = capped(r['truth'])
        per_bin[b][1] += 1
        per_bin[b][0] += capped(p['count']) == b
        if r['truth'] > 1:
            rec, prec = match(r['true_boundaries'], p['boundaries'])
            if rec is not None:
                recalls.append(rec)
            if prec is not None:
                precisions.append(prec)
    exact = sum(v[0] for v in per_bin.values())
    return {'exact': exact, 'n': len(rows), 'bins': {b: tuple(per_bin[b]) for b in sorted(per_bin)},
            'recall': float(np.mean(recalls)) if recalls else 0.0,
            'precision': float(np.mean(precisions)) if precisions else 0.0,
            'single_kept': sum(get(r)['count'] == 1 for r in rows if r['truth'] == 1),
            'n_single': sum(r['truth'] == 1 for r in rows)}


def line(name, s):
    bins = '  '.join(f"{s['bins'][b][0]:2}/{s['bins'][b][1]:<2}" for b in sorted(s['bins']))
    return (f"{name:22} {s['exact']:3}/{s['n']:<3} {s['exact'] / s['n']:4.0%}  {bins}   "
            f"{s['single_kept']:2}/{s['n_single']:<2}        {s['recall']:4.0%}   {s['precision']:4.0%}")


def main():
    results = {}
    for name, path in SAMPLES.items():
        entries = json.load(open(path))['chains']
        cath = read_cath_domains({e['pdb_id'].lower() + e['chain'] for e in entries})
        rows, errors = [], []
        for e in entries:
            try:
                rows.append(evaluate(e, cath))
            except Exception as exc:
                errors.append(f"{e['pdb_id']}{e['chain']}: {type(exc).__name__}: {exc}")
        results[name] = rows
        print(f"\n== {name}: {len(rows)} chains scored, {len(errors)} errors")
        for err in errors:
            print('   ', err)
        print(f"{'method':22} {'exact':>9}  k=1    k=2    k=3    k=4+    single kept  b.recall b.precision")
        print(line('length / 120', score(rows, lambda r: r['baseline'])))
        for t in THRESHOLDS:
            print(line(f'conductance < {t}', score(rows, lambda r, t=t: r['pred'][t])))

    tune = results['tune (seed 42)']
    best = max(THRESHOLDS, key=lambda t: score(tune, lambda r: r['pred'][t])['exact'])
    print(f"\nThreshold chosen on the tuning sample (best exact count): {best}")
    print(line(f'test, conductance<{best}', score(results['test (seed 7)'], lambda r: r['pred'][best])))
    print(line('test, length / 120', score(results['test (seed 7)'], lambda r: r['baseline'])))
    json.dump(results, open('test_data/experiments/eval_conductance.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
