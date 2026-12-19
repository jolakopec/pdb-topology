"""Per-structure topology features, the input to topology comparison.

Everything here is derived from one structure file and written as plain JSON
types, so users can select or combine properties themselves rather than being
given a single built-in score.

Crossover handedness follows Richardson (1976) PNAS 73:2619-2623
(doi:10.1073/pnas.73.8.2619): the chain leaves one end of a sheet, loops, and
re-enters a parallel strand; such connections are almost always right-handed.
"""
from pathlib import Path

import numpy as np

from .parser import ProteinStructure
from .sheets import compute_sheets


def _contact_weights(protein, path, chain, ss_list):
    """Contact strength between elements, as used for domain analysis."""
    from .visualizer import TopologyVisualizer

    viz = TopologyVisualizer(protein)
    viz._load_structure(str(path))
    viz._compute_ss_contacts(ss_list, chain)
    return viz._compute_contact_weights(ss_list, chain)


def _ca_coords(structure, chain):
    return {res.id[1]: np.asarray(res['CA'].coord, dtype=float)
            for res in structure[0][chain] if 'CA' in res}


def _element_geometry(ss, ca):
    """(centroid, axis) of an element from its C-alpha atoms."""
    pts = [ca[r] for r in range(ss.start, ss.end + 1) if r in ca]
    if len(pts) < 2:
        return None, None
    pts = np.asarray(pts)
    axis = pts[-1] - pts[0]
    norm = np.linalg.norm(axis)
    return pts.mean(axis=0), (axis / norm if norm else None)


def _crossovers(ss_list, sheet_model, ca):
    """Connections between parallel strands of one sheet, with handedness.

    Handedness is the sign of (axis x separation) . offset, where offset points
    from the strand pair towards the connecting loop. The convention is fixed
    so that TIM-barrel crossovers come out right-handed.
    """
    sheet_of = {}
    for n, sheet in enumerate(sheet_model.sheets):
        for strand in sheet.strands:
            sheet_of[strand] = n
    orientation = {(p.i, p.j): p.orientation for p in sheet_model.pairs}
    orientation.update({(p.j, p.i): p.orientation for p in sheet_model.pairs})

    strands = [i for i, ss in enumerate(ss_list) if ss.ss_type == 'E']
    out = []
    for a, b in zip(strands, strands[1:]):
        if sheet_of.get(a) is None or sheet_of.get(a) != sheet_of.get(b):
            continue
        if orientation.get((a, b)) != 'parallel':
            continue
        centre_a, axis_a = _element_geometry(ss_list[a], ca)
        centre_b, axis_b = _element_geometry(ss_list[b], ca)
        if axis_a is None or axis_b is None:
            continue
        loop = [ca[r] for r in range(ss_list[a].end + 1, ss_list[b].start) if r in ca]
        if not loop:
            continue
        axis = axis_a + axis_b
        axis /= np.linalg.norm(axis) or 1.0
        separation = centre_b - centre_a
        offset = np.mean(loop, axis=0) - (centre_a + centre_b) / 2.0
        triple = float(np.dot(np.cross(axis, separation), offset))
        out.append({
            'i': a, 'j': b,
            'between': [k for k in range(a + 1, b)],
            'handedness': 'right' if triple < 0 else 'left',
            'chirality_value': round(triple, 3),
        })
    return out



# Angle thresholds for classifying the angle between two element axes.
# Mirrors the tableau idea of Kamat & Lesk (2007) doi:10.1002/prot.21241,
# reduced to the three classes a designer reads off a diagram.
PARALLEL_BELOW = 60.0
ANTIPARALLEL_ABOVE = 120.0
# Helix packing: side-chain contact between helices plus fitted-axis distance.
HELIX_CONTACT_ANGSTROM = 4.5
HELIX_MIN_CONTACT_FRACTION = 0.25
HELIX_MAX_AXIS_DISTANCE = 12.5
HELIX_ALIGNED_DEGREES = 45.0


def _segment_distance(a0, a1, b0, b1):
    """Shortest distance between two line segments."""
    u, v = a1 - a0, b1 - b0
    w = a0 - b0
    uu, uv, vv = u @ u, u @ v, v @ v
    wu, wv = w @ u, w @ v
    denom = uu * vv - uv * uv
    if denom < 1e-9:  # near-parallel: sample along one segment
        return min(np.linalg.norm(a0 + t * u - b0 - np.clip(((a0 + t * u - b0) @ v) / (vv or 1), 0, 1) * v)
                   for t in (0.0, 0.5, 1.0))
    s = np.clip((uv * wv - vv * wu) / denom, 0.0, 1.0)
    t = np.clip((uu * wv - uv * wu) / denom, 0.0, 1.0)
    return float(np.linalg.norm((a0 + s * u) - (b0 + t * v)))


def helix_axis(points):
    """(start, end) of a helix axis fitted to its C-alpha trace, oriented N->C.

    Centroids of consecutive 4-residue windows lie on the axis; a line is fitted
    through them and the first and last centroids are projected onto it.
    """
    pts = np.asarray(points, dtype=float)
    if len(pts) < 5:
        return pts[0], pts[-1]
    centroids = np.array([pts[k:k + 4].mean(axis=0) for k in range(len(pts) - 3)])
    c = centroids.mean(axis=0)
    u = np.linalg.svd(centroids - c)[2][0]
    if u @ (pts[-1] - pts[0]) < 0:
        u = -u
    t = (centroids - c) @ u
    return c + t.min() * u, c + t.max() * u


def _orientations(ss_list, ca, weights):
    """Angle between axes for every contacting pair, with a coarse class."""
    out = []
    for (i, j), weight in sorted(weights.items()):
        if weight <= 0:
            continue
        _, axis_i = _element_geometry(ss_list[i], ca)
        _, axis_j = _element_geometry(ss_list[j], ca)
        if axis_i is None or axis_j is None:
            continue
        angle = float(np.degrees(np.arccos(np.clip(axis_i @ axis_j, -1.0, 1.0))))
        if angle < PARALLEL_BELOW:
            kind = 'parallel'
        elif angle > ANTIPARALLEL_ABOVE:
            kind = 'antiparallel'
        else:
            kind = 'crossing'
        out.append({'i': min(i, j), 'j': max(i, j),
                    'angle': round(angle, 1), 'class': kind})
    return out


def _helix_packing(structure, chain, ss_list, ca):
    """Every pair of helices in heavy-atom contact, with packing geometry."""
    from Bio.PDB import NeighborSearch

    helices = [i for i, ss in enumerate(ss_list) if ss.ss_type == 'H']
    owner = {}
    for i in helices:
        for r in range(ss_list[i].start, ss_list[i].end + 1):
            owner[r] = i
    atoms = [a for res in structure[0][chain] if res.id[0] == ' ' and res.id[1] in owner
             for a in res if a.element != 'H']
    touching = {}  # (helix, other helix) -> residues of helix touching the other
    for a, b in (NeighborSearch(atoms).search_all(HELIX_CONTACT_ANGSTROM) if atoms else []):
        ra, rb = a.get_parent().id[1], b.get_parent().id[1]
        ha, hb = owner[ra], owner[rb]
        if ha != hb:
            touching.setdefault((ha, hb), set()).add(ra)
            touching.setdefault((hb, ha), set()).add(rb)

    axes = {}
    for i in helices:
        pts = [ca[r] for r in range(ss_list[i].start, ss_list[i].end + 1) if r in ca]
        axes[i] = helix_axis(pts) if len(pts) >= 2 else None

    out = []
    for n, i in enumerate(helices):
        for j in helices[n + 1:]:
            if (i, j) not in touching or axes[i] is None or axes[j] is None:
                continue
            len_i = ss_list[i].end - ss_list[i].start + 1
            len_j = ss_list[j].end - ss_list[j].start + 1
            shorter, other, length = (i, j, len_i) if len_i <= len_j else (j, i, len_j)
            fraction = len(touching.get((shorter, other), ())) / length
            distance = _segment_distance(*axes[i], *axes[j])
            u, v = axes[i][1] - axes[i][0], axes[j][1] - axes[j][0]
            cos = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
            angle = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
            if angle < HELIX_ALIGNED_DEGREES:
                kind = 'parallel'
            elif angle > 180.0 - HELIX_ALIGNED_DEGREES:
                kind = 'antiparallel'
            else:
                kind = 'crossing'
            out.append({'i': i, 'j': j,
                        'contact_fraction': round(float(fraction), 3),
                        'axis_distance': round(float(distance), 2),
                        'angle': round(angle, 1), 'class': kind,
                        'packed': bool(fraction >= HELIX_MIN_CONTACT_FRACTION
                                       and distance <= HELIX_MAX_AXIS_DISTANCE)})
    return out


def _bundles(packing):
    """Helices joined by packed parallel or antiparallel pairs; crossings do not join."""
    neighbours = {}
    for p in packing:
        if p['packed'] and p['class'] != 'crossing':
            neighbours.setdefault(p['i'], set()).add(p['j'])
            neighbours.setdefault(p['j'], set()).add(p['i'])

    seen, groups = set(), []
    for start in sorted(neighbours):
        if start in seen:
            continue
        group, stack = set(), [start]
        while stack:
            current = stack.pop()
            if current not in group:
                group.add(current)
                stack.extend(neighbours[current])
        seen |= group
        groups.append({'helices': sorted(group), 'size': len(group)})
    return groups


def extract_features(path, chain=None):
    """Topology features of one chain, as JSON-ready plain types."""
    path = Path(path)
    protein = ProteinStructure(path)
    chains = protein.get_chains()
    if not chains:
        raise ValueError(f'{path}: no protein chains found')
    chain = chain or chains[0]

    ss_list = [s for s in protein.get_secondary_structures(chain) if s.ss_type in ('H', 'E')]
    if not ss_list:
        raise ValueError(f'{path}: no helices or strands found in chain {chain}')

    sheet_model = compute_sheets(protein.structure, chain, ss_list, dssp=protein.dssp_classic())
    ca = _ca_coords(protein.structure, chain)
    weights = _contact_weights(protein, path, chain, ss_list)
    packing = _helix_packing(protein.structure, chain, ss_list, ca)

    counts = {'H': 0, 'E': 0}
    elements = []
    for i, ss in enumerate(ss_list):
        counts[ss.ss_type] += 1
        elements.append({'index': i, 'type': ss.ss_type, 'start': ss.start, 'end': ss.end,
                         'length': ss.end - ss.start + 1,
                         'label': f"{'α' if ss.ss_type == 'H' else 'β'}{counts[ss.ss_type]}"})
    ss_string = ''.join(e['type'] for e in elements)

    return {
        'file': str(path),
        'chain': chain,
        'n_residues': len(ca),
        'n_elements': len(elements),
        'elements': elements,
        'ss_string': ss_string,
        'composition': {'H': ss_string.count('H'), 'E': ss_string.count('E')},
        'sheets': [{'strands': s.strands, 'order': s.order, 'closed': s.closed,
                    'bifurcated': s.bifurcated, 'size': len(s.strands)}
                   for s in sheet_model.sheets],
        'pairs': [{'i': p.i, 'j': p.j, 'orientation': p.orientation, 'n_bridges': p.n_bridges}
                  for p in sheet_model.pairs],
        'strand_direction': {str(k): v for k, v in sorted(sheet_model.direction.items())},
        'multi_sheet_strands': sheet_model.multi_sheet_strands,
        'crossovers': _crossovers(ss_list, sheet_model, ca),
        'orientations': _orientations(ss_list, ca, weights),
        'helix_packing': packing,
        'bundles': _bundles(packing),
        'contacts': [{'i': i, 'j': j, 'weight': round(float(w), 4)}
                     for (i, j), w in sorted(weights.items()) if w > 0],
    }
