"""Beta-sheet model from DSSP bridge partners.

Strand pairing (parallel/antiparallel), sheet membership, strand order and
strand directions, read from mkdssp's classic output (bridge labels, BP1/BP2,
sheet label). Sheet ordering follows the TOPS approach (Westhead et al. 1999,
Protein Sci 8:897-904): walk bridge partners from an edge strand; closed
sheets (barrels) are opened at the first strand in sequence.
"""
from collections import defaultdict
from dataclasses import dataclass, field

from .parser import run_dssp_classic


@dataclass(frozen=True)
class StrandPair:
    i: int                # index into ss_list (i < j)
    j: int
    orientation: str      # 'parallel' or 'antiparallel'
    n_bridges: int        # number of residue bridges between the strands


@dataclass
class Sheet:
    strands: list         # ss_list indices, sorted
    order: list           # ss_list indices, left-to-right across the sheet
    closed: bool          # True for barrels (pairing graph has a cycle)
    bifurcated: bool      # True if a strand has more than two partners


@dataclass
class SheetModel:
    pairs: list = field(default_factory=list)
    sheets: list = field(default_factory=list)
    direction: dict = field(default_factory=dict)          # strand index -> +1 / -1 within its sheet
    dssp_sheet_groups: dict = field(default_factory=dict)  # DSSP sheet label -> strand indices
    multi_sheet_strands: list = field(default_factory=list)  # strands DSSP puts in >1 sheet


def _parse_classic(lines, renamed):
    """Per DSSP residue number: (chain, resseq, bridge labels, bp1, bp2, sheet label)."""
    start = next(n for n, l in enumerate(lines) if l.startswith('  #  RESIDUE')) + 1
    rows = {}
    for line in lines[start:]:
        if line[13] == '!':  # chain break marker
            continue
        num = int(line[0:5])
        chain = line[11]
        rows[num] = dict(
            chain=renamed.get(chain, chain),
            resseq=int(line[5:10]),
            labels=line[23:25],
            bp=(int(line[25:29]), int(line[29:33])),
            sheet=line[33].strip(),
        )
    return rows


def compute_sheets(structure, chain, ss_list, dssp=None):
    """Build the sheet model for ``chain``; strands are the 'E' entries of ``ss_list``.

    ``dssp`` is an already-computed (lines, renamed) pair from
    ``parser.run_dssp_classic``; without it DSSP is run here.
    """
    lines, renamed = dssp or run_dssp_classic(structure[0])
    rows = _parse_classic(lines, renamed)

    strand_of = {}
    for idx, ss in enumerate(ss_list):
        if ss.ss_type == 'E':
            for r in range(ss.start, ss.end + 1):
                strand_of[r] = idx

    bridges = defaultdict(lambda: [0, 0])  # (i, j) -> [parallel count, antiparallel count]
    dssp_groups = defaultdict(set)
    for num, row in rows.items():
        if row['chain'] != chain or row['resseq'] not in strand_of:
            continue
        i = strand_of[row['resseq']]
        if row['sheet']:
            dssp_groups[row['sheet']].add(i)
        for label, partner in zip(row['labels'], row['bp']):
            other = rows.get(partner)
            if not partner or other is None or other['chain'] != chain:
                continue
            j = strand_of.get(other['resseq'])
            if j is None or j == i:
                continue
            key = (min(i, j), max(i, j))
            bridges[key][0 if label.islower() else 1] += 1

    pairs = [StrandPair(i, j, 'parallel' if par >= anti else 'antiparallel', (par + anti) // 2)
             for (i, j), (par, anti) in sorted(bridges.items())]

    neighbours = defaultdict(list)
    orient = {}
    for p in pairs:
        neighbours[p.i].append(p.j)
        neighbours[p.j].append(p.i)
        orient[(p.i, p.j)] = orient[(p.j, p.i)] = p.orientation

    sheets, direction, seen = [], {}, set()
    for start in sorted(neighbours):
        if start in seen:
            continue
        component, stack = set(), [start]
        while stack:
            s = stack.pop()
            if s not in component:
                component.add(s)
                stack.extend(neighbours[s])
        seen |= component
        n_edges = sum(len(neighbours[s]) for s in component) // 2
        closed = n_edges >= len(component)
        edges = sorted(s for s in component if len(neighbours[s]) == 1)
        first = edges[0] if edges and not closed else min(component)

        order, visited = [], set()

        def walk(s):
            visited.add(s)
            order.append(s)
            for t in sorted(neighbours[s]):
                if t not in visited:
                    walk(t)
                    if closed:  # follow the ring one way only
                        break

        walk(first)
        for s in sorted(component - visited):  # leftovers from bifurcations
            order.append(s)

        direction[order[0]] = 1
        for a, b in zip(order, order[1:]):
            if (a, b) in orient:
                direction[b] = direction[a] * (1 if orient[(a, b)] == 'parallel' else -1)
            else:
                linked = next((t for t in neighbours[b] if t in direction), None)
                ref = direction[linked] if linked is not None else 1
                same = linked is None or orient[(linked, b)] == 'parallel'
                direction[b] = ref * (1 if same else -1)

        sheets.append(Sheet(strands=sorted(component), order=order, closed=closed,
                            bifurcated=any(len(neighbours[s]) > 2 for s in component)))

    membership = defaultdict(int)
    for members in dssp_groups.values():
        for i in members:
            membership[i] += 1
    return SheetModel(pairs=pairs, sheets=sheets, direction=direction,
                      dssp_sheet_groups={k: sorted(v) for k, v in dssp_groups.items()},
                      multi_sheet_strands=sorted(i for i, n in membership.items() if n > 1))
