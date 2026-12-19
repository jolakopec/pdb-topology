"""Can conductance give a probability, does chain length help, do SS elements help?

For both CATH samples (see eval_conductance.py) every candidate split with
conductance < CANDIDATE_LIMIT is recorded with: its conductance, the length of
the part being split, and whether it is real (each chain cut it makes lies within
+-20 residues of a CATH boundary).

  A. calibration: fraction of real splits per conductance bin
  B. P(real | conductance [, part length]) by logistic regression fitted on the
     tuning sample, scored on the test sample (log-loss), and used as a stopping
     rule (split while P >= 0.5)
  C. cuts restricted to loops (not inside a DSSP helix or strand)

Run: docker compose run --rm --entrypoint python pdb-topology scripts/eval_conductance_calibration.py
"""
import io
import json
import contextlib
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from pdb_topology.conductance_domains import best_segment_cut, residue_contacts, loop_mask, _sub_allowed
from pdb_topology.parser import ProteinStructure
from eval_conductance import (SAMPLES, MIN_SIZE, BOUNDARY_TOLERANCE, read_cath_domains,
                              truth_labels, boundaries, match, capped)

CANDIDATE_LIMIT = 0.3
BINS = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30)


def grow(a, accept, allowed, n_chain):
    """Recursive splitting; ``accept(features)`` decides each cut. Returns (domains, cuts)."""
    cuts = []

    def split(members):
        cut = best_segment_cut(a[np.ix_(members, members)], MIN_SIZE, _sub_allowed(allowed, members))
        if cut is None:
            return [members]
        chain_cuts = [int(members[k]) for k in (cut['start'], cut['end']) if 0 < k < len(members)]
        feat = {'conductance': cut['conductance'], 'part': len(members), 'chain': n_chain,
                'chain_cuts': chain_cuts}
        if not accept(feat):
            return [members]
        cuts.append(feat)
        inner = np.zeros(len(members), dtype=bool)
        inner[cut['start']:cut['end']] = True
        return split(members[inner]) + split(members[~inner])

    return split(np.arange(len(a))), cuts


def labels_from(domains, n):
    label = np.full(n, -1)
    for d, members in enumerate(domains):
        label[members] = d
    return label


def load(sample_path):
    entries = json.load(open(sample_path))['chains']
    cath = read_cath_domains({e['pdb_id'].lower() + e['chain'] for e in entries})
    chains = []
    for e in entries:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            protein = ProteinStructure(e['file'], detect_domains=False)
        residues, a = residue_contacts(protein.structure, e['chain'])
        truth = truth_labels(residues, cath[e['pdb_id'].lower() + e['chain']])
        chains.append({'id': e['pdb_id'] + e['chain'], 'a': a, 'n': len(residues),
                       'truth': len(cath[e['pdb_id'].lower() + e['chain']]),
                       'true_b': boundaries(truth),
                       'loops': loop_mask(protein.get_secondary_structures(e['chain']), residues)})
    return chains


def candidates(chains, allowed_key=None):
    rows = []
    for c in chains:
        allowed = c['loops'] if allowed_key else None
        _, cuts = grow(c['a'], lambda f: f['conductance'] < CANDIDATE_LIMIT, allowed, c['n'])
        for f in cuts:
            f['real'] = all(any(abs(x - t) <= BOUNDARY_TOLERANCE for t in c['true_b'])
                            for x in f['chain_cuts'])
            rows.append(f)
    return rows


def features(rows, with_length):
    x = [[np.log(max(r['conductance'], 1e-4))] + ([np.log(r['part'])] if with_length else [])
         for r in rows]
    return np.array(x), np.array([r['real'] for r in rows], dtype=int)


def evaluate(chains, accept, use_loops):
    per_bin, rec, prec = defaultdict(lambda: [0, 0]), [], []
    for c in chains:
        domains, _ = grow(c['a'], accept, c['loops'] if use_loops else None, c['n'])
        b = capped(c['truth'])
        per_bin[b][1] += 1
        per_bin[b][0] += capped(len(domains)) == b
        if c['truth'] > 1:
            r, p = match(c['true_b'], boundaries(labels_from(domains, c['n'])))
            if r is not None:
                rec.append(r)
            if p is not None:
                prec.append(p)
    exact = sum(v[0] for v in per_bin.values())
    bins = '  '.join(f"{per_bin[k][0]:2}/{per_bin[k][1]:<2}" for k in sorted(per_bin))
    return f"{exact:3}/{len(chains)}  {bins}   recall {np.mean(rec):4.0%}  precision {np.mean(prec):4.0%}"


def main():
    tune, test = (load(p) for p in SAMPLES.values())

    print('A. Calibration: fraction of candidate splits that are real, by conductance')
    rows_all = candidates(tune) + candidates(test)
    print(f"{'conductance':>14} {'splits':>7} {'real':>6}")
    for lo, hi in zip(BINS, BINS[1:]):
        sel = [r for r in rows_all if lo <= r['conductance'] < hi]
        if sel:
            print(f"{lo:5.2f} - {hi:4.2f}   {len(sel):7} {np.mean([r['real'] for r in sel]):6.0%}")

    print('\nB. Logistic P(real), fitted on tuning sample, scored on test sample')
    rows_tune, rows_test = candidates(tune), candidates(test)
    models = {}
    for with_length in (False, True):
        xt, yt = features(rows_tune, with_length)
        xs, ys = features(rows_test, with_length)
        m = LogisticRegression().fit(xt, yt)
        models[with_length] = m
        name = 'conductance + part length' if with_length else 'conductance only'
        print(f"  {name:28} test log-loss {log_loss(ys, m.predict_proba(xs)[:, 1]):.3f}"
              f"   coefficients {np.round(m.coef_[0], 2).tolist()}")
    print(f"  {'(always predict base rate)':28} test log-loss "
          f"{log_loss(ys, np.full(len(ys), yt.mean())):.3f}")

    def prob_rule(with_length):
        m = models[with_length]
        def accept(f):
            x = [np.log(max(f['conductance'], 1e-4))] + ([np.log(f['part'])] if with_length else [])
            return m.predict_proba([x])[0, 1] >= 0.5
        return accept

    print('\nC. Test sample (seed 7): count exact, per bin k=1 k=2 k=3 k=4+, boundaries +-20')
    for use_loops in (False, True):
        tag = 'cuts in loops only' if use_loops else 'cuts anywhere'
        for t in (0.06, 0.08):
            print(f"  {tag:20} conductance < {t:<5}       "
                  + evaluate(test, lambda f, t=t: f['conductance'] < t, use_loops))
        print(f"  {tag:20} P(real) >= 0.5, conductance only   " + evaluate(test, prob_rule(False), use_loops))
        print(f"  {tag:20} P(real) >= 0.5, + part length      " + evaluate(test, prob_rule(True), use_loops))


if __name__ == '__main__':
    main()
