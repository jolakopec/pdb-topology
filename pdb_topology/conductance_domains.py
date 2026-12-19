"""Domains as parts of the chain that share few contacts with the rest.

Residues are nodes; two residues are in contact when any heavy atoms are within
CONTACT_ANGSTROM. For a part S of the chain,

    conductance(S) = contacts between S and the rest / contacts of the smaller side

The best cut is searched exactly over all "one sequence segment versus the rest"
partitions, which covers two consecutive domains (one chain cut) and an inserted
domain (two chain cuts). A cut is kept when its conductance is below a threshold
and both sides are long enough; each side is then split again the same way.
"""
import numpy as np

CONTACT_ANGSTROM = 4.5


def residue_contacts(structure, chain):
    """(residues, contact matrix) for the standard residues of ``chain`` in model 0."""
    from Bio.PDB import NeighborSearch

    residues = [r for r in structure[0][chain] if r.id[0] == ' ' and 'CA' in r]
    index = {r.get_full_id(): n for n, r in enumerate(residues)}
    atoms = [a for r in residues for a in r if a.element != 'H']
    a = np.zeros((len(residues), len(residues)))
    for x, y in NeighborSearch(atoms).search_all(CONTACT_ANGSTROM):
        i, j = index[x.get_parent().get_full_id()], index[y.get_parent().get_full_id()]
        if i != j:
            a[i, j] = a[j, i] = 1.0
    return residues, a


def best_segment_cut(a, min_size=40, allowed=None):
    """Lowest-conductance split of ``a`` into residues [start, end) versus the rest.

    ``allowed`` (bool, length n + 1) marks positions where the chain may be cut;
    position p is the gap before residue p. Default: anywhere.
    Returns {'start', 'end', 'conductance'} or None if no split leaves both sides
    at least ``min_size`` residues.
    """
    n = len(a)
    if n < 2 * min_size:
        return None
    deg = a.sum(axis=1)
    total = deg.sum()
    p = np.zeros((n + 1, n + 1))
    p[1:, 1:] = a.cumsum(axis=0).cumsum(axis=1)
    d = np.diag(p)
    inside = d[None, :] + d[:, None] - p - p.T          # contacts within [a, b), counted twice
    cd = np.r_[0.0, deg.cumsum()]
    vol = cd[None, :] - cd[:, None]                     # volume of [a, b)
    cut = vol - inside
    smaller = np.minimum(vol, total - vol)
    size = np.arange(n + 1)[None, :] - np.arange(n + 1)[:, None]
    ok = (size >= min_size) & (n - size >= min_size) & (smaller > 0)
    if allowed is not None:
        ok &= allowed[:, None] & allowed[None, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        phi = np.where(ok, cut / smaller, np.inf)
    start, end = np.unravel_index(np.argmin(phi), phi.shape)
    if not np.isfinite(phi[start, end]):
        return None
    return {'start': int(start), 'end': int(end), 'conductance': float(phi[start, end])}


def split_by_conductance(a, threshold, min_size=40, allowed=None):
    """Recursively split while the best cut has conductance below ``threshold``.

    ``allowed`` as in best_segment_cut, for the full chain.

    Returns a list of domains, each {'residues': sorted indices into ``a``,
    'conductance': conductance of the cut that separated it (None if never split)}.
    """
    def split(members, phi):
        cut = best_segment_cut(a[np.ix_(members, members)], min_size, _sub_allowed(allowed, members))
        if cut is None or cut['conductance'] >= threshold:
            return [{'residues': members.tolist(), 'conductance': phi}]
        inner = np.zeros(len(members), dtype=bool)
        inner[cut['start']:cut['end']] = True
        return (split(members[inner], cut['conductance'])
                + split(members[~inner], cut['conductance']))

    return split(np.arange(len(a)), None)


def _sub_allowed(allowed, members):
    """Cut positions for a subset of residues; joins between non-adjacent residues stay open."""
    if allowed is None:
        return None
    sub = np.ones(len(members) + 1, dtype=bool)
    for k in range(1, len(members)):
        if members[k] == members[k - 1] + 1:
            sub[k] = allowed[members[k]]
    return sub


# Measured on 200 CATH chains (scripts/eval_conductance_calibration.py): for splits
# with conductance below `upper`, the fraction whose chain cuts lie within 20 residues
# of a CATH boundary, and how many splits that fraction is based on.
CALIBRATION = ((0.02, 0.75, 52), (0.04, 0.71, 113), (0.06, 0.51, 135), (0.08, 0.37, 124),
               (0.10, 0.17, 168), (0.12, 0.09, 185), (0.15, 0.04, 239), (0.20, 0.07, 203),
               (0.30, 0.00, 29))
DEFAULT_THRESHOLD = 0.08   # best domain-count accuracy on the tuning sample
CERTAIN_BELOW = 0.04       # splits below this matched CATH >= 71% of the time


def measured_rate(conductance):
    """(fraction real, number of splits) for this conductance, or None if not measured."""
    for upper, rate, n in CALIBRATION:
        if conductance < upper:
            return rate, n
    return None


def loop_mask(ss_list, residues):
    """allowed[p] is False when the gap before residue p lies inside a helix or strand."""
    pos = {r.id[1]: n for n, r in enumerate(residues)}
    allowed = np.ones(len(residues) + 1, dtype=bool)
    for ss in ss_list:
        if ss.ss_type in ('H', 'E'):
            inside = [pos[r] for r in range(ss.start + 1, ss.end + 1) if r in pos and r - 1 in pos]
            allowed[inside] = False
    return allowed


def split_into(a, n_parts, min_size=40, allowed=None):
    """Exactly ``n_parts`` parts (if possible): repeatedly make the lowest-conductance cut."""
    parts = [{'residues': np.arange(len(a)), 'conductance': None}]
    while len(parts) < n_parts:
        best = None
        for k, part in enumerate(parts):
            m = part['residues']
            cut = best_segment_cut(a[np.ix_(m, m)], min_size, _sub_allowed(allowed, m))
            if cut and (best is None or cut['conductance'] < best[1]['conductance']):
                best = (k, cut)
        if best is None:
            break
        k, cut = best
        m = parts.pop(k)['residues']
        inner = np.zeros(len(m), dtype=bool)
        inner[cut['start']:cut['end']] = True
        parts[k:k] = [{'residues': m[inner], 'conductance': cut['conductance']},
                      {'residues': m[~inner], 'conductance': cut['conductance']}]
    return [{'residues': p['residues'].tolist(), 'conductance': p['conductance']} for p in parts]


def _ranges(indices, residues):
    """Consecutive residue indices -> [(first, last)] in PDB numbering."""
    out = []
    for i in sorted(indices):
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [(residues[s].id[1], residues[e].id[1]) for s, e in out]


def find_domains(structure, chain, ss_list, threshold=DEFAULT_THRESHOLD, n_domains=None,
                 min_size=40):
    """Domains of ``chain`` with the evidence for each split.

    Returns {'domains': [{'ranges', 'conductance'}], 'near_miss': lowest conductance
    of a cut that was not made (or None), 'uncertain': [reasons]}. A split is
    uncertain when its conductance is CERTAIN_BELOW or more.
    Domains are ordered by their first residue.
    """
    residues, a = residue_contacts(structure, chain)
    allowed = loop_mask(ss_list, residues)
    if n_domains:
        parts = split_into(a, n_domains, min_size, allowed)
    else:
        parts = split_by_conductance(a, threshold, min_size, allowed)

    near_miss = None
    for p in parts:
        m = np.asarray(p['residues'])
        cut = best_segment_cut(a[np.ix_(m, m)], min_size, _sub_allowed(allowed, m))
        if cut and (near_miss is None or cut['conductance'] < near_miss):
            near_miss = cut['conductance']

    uncertain = []
    made = sorted({p['conductance'] for p in parts if p['conductance'] is not None})
    for phi in made:
        if phi >= CERTAIN_BELOW:
            uncertain.append(f'a split has conductance {phi:.3f}')

    domains = sorted(({'ranges': _ranges(p['residues'], residues), 'conductance': p['conductance']}
                      for p in parts), key=lambda d: d['ranges'][0][0])
    return {'domains': domains, 'near_miss': near_miss, 'uncertain': uncertain}
