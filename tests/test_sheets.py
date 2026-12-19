"""Sheet model from DSSP bridge partners (strand pairing, sheets, order, directions).

Truth comes from DSSP's own sheet labels and from textbook structural facts,
not from hand-entered expectations.
"""
import pytest

from pdb_topology.parser import ProteinStructure
from pdb_topology.sheets import compute_sheets

BENCH = 'test_data/benchmark'


def _model(pdb, chain='A'):
    protein = ProteinStructure(f'{BENCH}/{pdb}.pdb')
    ss_list = [s for s in protein.get_secondary_structures(chain) if s.ss_type in ('H', 'E')]
    return compute_sheets(protein.structure, chain, ss_list), ss_list


@pytest.fixture(scope='module')
def tim():
    return _model('1TIM')


def test_tim_barrel_is_closed_sheet_of_eight_parallel_strands(tim):
    model, _ = tim
    barrel = max(model.sheets, key=lambda s: len(s.strands))
    assert len(barrel.strands) == 8
    assert barrel.closed, "TIM barrel sheet should close on itself"
    pairs = [p for p in model.pairs if p.i in barrel.strands and p.j in barrel.strands]
    assert pairs and all(p.orientation == 'parallel' for p in pairs)


def test_tim_barrel_order_follows_sequence(tim):
    model, _ = tim
    barrel = max(model.sheets, key=lambda s: len(s.strands))
    order = barrel.order
    n = len(order)
    seq = sorted(order)
    rotations = [seq[k:] + seq[:k] for k in range(n)]
    assert order in rotations or order[::-1] in rotations, order


def test_parallel_strands_point_the_same_way(tim):
    model, _ = tim
    for p in model.pairs:
        same = model.direction[p.i] == model.direction[p.j]
        assert same == (p.orientation == 'parallel'), p


def _merge_overlapping(groups):
    merged = []
    for g in map(set, groups):
        for m in [m for m in merged if m & g]:
            merged.remove(m)
            g |= m
        merged.append(g)
    return sorted(sorted(g) for g in merged)


@pytest.mark.parametrize('pdb', ['1TIM', '1IGT', '1EDH', '2SRC', '1GKY'])
def test_sheets_match_dssp_sheet_labels(pdb):
    """DSSP labels sheets per residue, so one long strand can sit in two DSSP sheets
    (e.g. 2SRC 196-206). At strand level those sheets are one connected sheet."""
    model, _ = _model(pdb)
    ours = sorted(sorted(s.strands) for s in model.sheets)
    assert ours == _merge_overlapping(model.dssp_sheet_groups.values())


def test_strand_in_two_dssp_sheets_is_reported():
    model, ss_list = _model('2SRC')
    spanning = [ss_list[i].start for i in model.multi_sheet_strands]
    assert 196 in spanning, spanning


@pytest.mark.parametrize('pdb', ['1IGT', '1EDH', '2SRC'])
def test_consecutive_strands_with_short_loop_pair_antiparallel(pdb):
    """A beta-hairpin: sequence-adjacent strands joined by <=5 residues are antiparallel."""
    model, ss_list = _model(pdb)
    checked = 0
    for p in model.pairs:
        a, b = sorted((p.i, p.j))
        between = [k for k in range(a + 1, b)]
        loop = ss_list[b].start - ss_list[a].end - 1
        if not between and loop <= 5:
            assert p.orientation == 'antiparallel', (pdb, p, loop)
            checked += 1
    assert checked, f"{pdb}: expected at least one hairpin"
