"""Pairwise and all-vs-all topology comparison.

Each property is reported on its own, from 0 (identical) to 1 (completely
different). No combined score is imposed: which properties matter, and how to
weight or cluster them, is the user's decision.

Elements of the two structures are matched by aligning their secondary
structure strings, so insertions and deletions are handled and absolute residue
numbering does not matter.
"""
from collections import Counter

PROPERTY_DESCRIPTIONS = {
    'element_count': 'difference in number of helices and strands',
    'ss_string': 'edit distance between the helix/strand sequences',
    'composition': 'difference in how many helices and how many strands',
    'sheet_count': 'difference in number of beta sheets',
    'sheet_sizes': 'difference in the sizes of the beta sheets',
    'strand_pairing': 'strand pairs present in one structure but not the other',
    'pair_orientation': 'shared strand pairs that differ in parallel/antiparallel',
    'strand_order': 'differences in the order of strands across a sheet',
    'crossover_handedness': 'shared crossover connections that differ in handedness',
    'contact_graph': 'element-element contacts present in one structure but not the other',
    'packing_orientation': 'contacting element pairs held at a different angle '
                           '(parallel / antiparallel / crossing)',
    'bundle_sizes': 'difference in the sizes of the helix bundles',
    'boundary_shift': 'how far matched elements shift along the sequence',
}


def _align(a, b):
    """Needleman-Wunsch over helix/strand strings; returns (i_a, i_b) pairs with None for gaps."""
    n, m = len(a), len(b)
    score = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        score[i][0] = -i
    for j in range(1, m + 1):
        score[0][j] = -j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diagonal = score[i - 1][j - 1] + (1 if a[i - 1] == b[j - 1] else -1)
            score[i][j] = max(diagonal, score[i - 1][j] - 1, score[i][j - 1] - 1)

    pairs, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and score[i][j] == score[i - 1][j - 1] + (1 if a[i - 1] == b[j - 1] else -1):
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and score[i][j] == score[i - 1][j] - 1:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    return list(reversed(pairs))


def _ratio(difference, total):
    return round(difference / total, 6) if total else 0.0


def _jaccard(set_a, set_b):
    union = set_a | set_b
    return _ratio(len(union - (set_a & set_b)), len(union))


def _size_distance(a, b):
    """Compare group sizes by pairing each with its closest counterpart.

    An exact multiset distance would call a 7-strand sheet and a 6-strand sheet
    completely different; this scores the difference relative to the sizes.
    """
    a, b = sorted(a, reverse=True), sorted(b, reverse=True)
    if not a and not b:
        return 0.0
    if len(a) < len(b):  # drive from the longer list so the result is symmetric
        a, b = b, a
    remaining = list(b)
    difference = total = 0
    for size in a:
        if remaining:
            closest = min(remaining, key=lambda other: abs(other - size))
            remaining.remove(closest)
            difference += abs(size - closest)
            total += max(size, closest)
        else:
            difference += size
            total += size
    for size in remaining:
        difference += size
        total += size
    return _ratio(difference, total)


def _multiset_distance(a, b):
    ca, cb = Counter(a), Counter(b)
    shared = sum((ca & cb).values())
    total = sum(ca.values()) + sum(cb.values())
    return _ratio(total - 2 * shared, total)


def _kendall_distance(order_a, order_b):
    """Fraction of strand pairs whose relative order differs."""
    common = [x for x in order_a if x in set(order_b)]
    if len(common) < 2:
        return 0.0
    rank_b = {x: n for n, x in enumerate(order_b)}
    discordant = total = 0
    for x in range(len(common)):
        for y in range(x + 1, len(common)):
            total += 1
            if (rank_b[common[x]] > rank_b[common[y]]) != (x > y):
                discordant += 1
    return _ratio(discordant, total)


def compare_features(a, b):
    """Compare two feature dicts from topology_features.extract_features."""
    alignment = _align(a['ss_string'], b['ss_string'])
    matched = [(i, j) for i, j in alignment if i is not None and j is not None]
    a2b = dict(matched)
    differences = []

    na, nb = a['n_elements'], b['n_elements']
    props = {'element_count': _ratio(abs(na - nb), max(na, nb))}
    if na != nb:
        differences.append(f"{na} elements vs {nb}")

    mismatches = sum(1 for i, j in alignment if i is None or j is None
                     or a['elements'][i]['type'] != b['elements'][j]['type'])
    props['ss_string'] = _ratio(mismatches, len(alignment))
    props['composition'] = _multiset_distance(a['ss_string'], b['ss_string'])
    if a['composition'] != b['composition']:
        differences.append(f"composition {a['composition']['H']}H/{a['composition']['E']}E "
                           f"vs {b['composition']['H']}H/{b['composition']['E']}E")

    sheets_a, sheets_b = a['sheets'], b['sheets']
    props['sheet_count'] = _ratio(abs(len(sheets_a) - len(sheets_b)),
                                  max(len(sheets_a), len(sheets_b), 1))
    props['sheet_sizes'] = _size_distance([s['size'] for s in sheets_a],
                                          [s['size'] for s in sheets_b])
    if sorted(s['size'] for s in sheets_a) != sorted(s['size'] for s in sheets_b):
        differences.append(f"sheets of sizes {sorted(s['size'] for s in sheets_a)} "
                           f"vs {sorted(s['size'] for s in sheets_b)}")

    # Both sides are restricted to the matched core, so the result is symmetric;
    # elements present in only one structure are reported by element_count/ss_string.
    matched_b = set(a2b.values())
    pairs_a = {(a2b[p['i']], a2b[p['j']]): p['orientation']
               for p in a['pairs'] if p['i'] in a2b and p['j'] in a2b}
    pairs_b = {(p['i'], p['j']): p['orientation'] for p in b['pairs']
               if p['i'] in matched_b and p['j'] in matched_b}
    props['strand_pairing'] = _jaccard(set(pairs_a), set(pairs_b))
    for key in sorted(set(pairs_a) ^ set(pairs_b)):
        side = 'only in A' if key in pairs_a else 'only in B'
        differences.append(f"strand pair {key} {side}")

    shared = set(pairs_a) & set(pairs_b)
    flipped = [k for k in sorted(shared) if pairs_a[k] != pairs_b[k]]
    props['pair_orientation'] = _ratio(len(flipped), len(shared))
    for key in flipped:
        differences.append(f"strand pair {key} is {pairs_a[key]} in A but {pairs_b[key]} in B")

    order_distances = []
    for sheet_a in sheets_a:
        translated = [a2b[i] for i in sheet_a['order'] if i in a2b]
        if len(translated) < 2:
            continue
        best = max(sheets_b, key=lambda s: len(set(translated) & set(s['order'])), default=None)
        if best and len(set(translated) & set(best['order'])) >= 2:
            distance = _kendall_distance(translated, best['order'])
            order_distances.append(distance)
            if distance:
                differences.append(f"strand order differs in a sheet of {sheet_a['size']} strands")
    props['strand_order'] = round(sum(order_distances) / len(order_distances), 6) if order_distances else 0.0

    cross_a = {(a2b[c['i']], a2b[c['j']]): c['handedness']
               for c in a['crossovers'] if c['i'] in a2b and c['j'] in a2b}
    cross_b = {(c['i'], c['j']): c['handedness'] for c in b['crossovers']
               if c['i'] in matched_b and c['j'] in matched_b}
    shared_cross = set(cross_a) & set(cross_b)
    differing = [k for k in sorted(shared_cross) if cross_a[k] != cross_b[k]]
    props['crossover_handedness'] = _ratio(len(differing), len(shared_cross))
    for key in differing:
        differences.append(f"crossover {key} is {cross_a[key]}-handed in A but {cross_b[key]}-handed in B")

    contacts_a = {(a2b[c['i']], a2b[c['j']]) for c in a['contacts'] if c['i'] in a2b and c['j'] in a2b}
    contacts_b = {(c['i'], c['j']) for c in b['contacts']
                  if c['i'] in matched_b and c['j'] in matched_b}
    props['contact_graph'] = _jaccard(contacts_a, contacts_b)

    orient_a = {(a2b[o['i']], a2b[o['j']]): o['class'] for o in a.get('orientations', [])
                if o['i'] in a2b and o['j'] in a2b}
    orient_b = {(o['i'], o['j']): o['class'] for o in b.get('orientations', [])
                if o['i'] in matched_b and o['j'] in matched_b}
    shared_orient = set(orient_a) & set(orient_b)
    turned = [k for k in sorted(shared_orient) if orient_a[k] != orient_b[k]]
    props['packing_orientation'] = _ratio(len(turned), len(shared_orient))
    for key in turned[:10]:
        differences.append(f"elements {key} are {orient_a[key]} in A but {orient_b[key]} in B")

    props['bundle_sizes'] = _size_distance([x['size'] for x in a.get('bundles', [])],
                                           [x['size'] for x in b.get('bundles', [])])

    shifts = []
    for i, j in matched:
        shifts.append(b['elements'][j]['start'] - a['elements'][i]['start'])
    if shifts:
        offset = sorted(shifts)[len(shifts) // 2]  # ignore a global renumbering
        lengths = [a['elements'][i]['length'] for i, _ in matched]
        mean_length = sum(lengths) / len(lengths)
        mean_shift = sum(abs(s - offset) for s in shifts) / len(shifts)
        props['boundary_shift'] = round(min(1.0, mean_shift / mean_length), 6) if mean_length else 0.0
    else:
        props['boundary_shift'] = 0.0

    return {'properties': props,
            'property_descriptions': dict(PROPERTY_DESCRIPTIONS),
            'n_matched_elements': len(matched),
            'alignment': [[i, j] for i, j in alignment],
            'differences': differences}


def compare_set(features_by_name):
    """All-vs-all comparison; returns one symmetric matrix per property."""
    names = sorted(features_by_name)
    matrices = {key: [[0.0] * len(names) for _ in names] for key in PROPERTY_DESCRIPTIONS}
    pair_differences = {}
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            result = compare_features(features_by_name[names[x]], features_by_name[names[y]])
            for key, value in result['properties'].items():
                matrices[key][x][y] = matrices[key][y][x] = value
            if result['differences']:
                pair_differences[f'{names[x]}|{names[y]}'] = result['differences']
    return {'names': names,
            'property_descriptions': dict(PROPERTY_DESCRIPTIONS),
            'matrices': matrices,
            'differences': pair_differences}
