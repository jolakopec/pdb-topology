"""Domain splitting by conductance of the residue contact graph.

conductance(S) = contacts leaving S / contacts of the smaller side. A part that
shares few of its contacts with the rest of the chain is a detached moiety.
"""
import numpy as np

from pdb_topology.conductance_domains import best_segment_cut, split_by_conductance


def _blocks(sizes, inside=0.3, between=0.005, seed=0):
    """Random residue contact matrix with dense blocks along the sequence."""
    rng = np.random.default_rng(seed)
    n = sum(sizes)
    label = np.repeat(np.arange(len(sizes)), sizes)
    p = np.where(label[:, None] == label[None, :], inside, between)
    a = (rng.random((n, n)) < p).astype(float)
    a = np.triu(a, 1)
    a = a + a.T
    idx = np.arange(n - 1)
    a[idx, idx + 1] = a[idx + 1, idx] = 1.0  # chain connectivity
    return a, label


def test_best_cut_finds_two_consecutive_domains():
    a, _ = _blocks([80, 60])
    cut = best_segment_cut(a, min_size=40)
    assert {cut['start'], cut['end']} & {80}, cut  # boundary at residue 80
    assert cut['conductance'] < 0.05


def test_best_cut_finds_an_inserted_domain():
    """Domain B (residues 60-129) inserted into domain A (0-59, 130-199)."""
    two, _ = _blocks([130, 70])  # A = residues 0-129, B = 130-199
    order = np.r_[0:60, 130:200, 60:130]  # sequence: A part 1, B, A part 2
    a = two[np.ix_(order, order)]
    idx = np.arange(len(a) - 1)
    a[idx, idx + 1] = a[idx + 1, idx] = 1.0
    cut = best_segment_cut(a, min_size=40)
    assert abs(cut['start'] - 60) <= 2 and abs(cut['end'] - 130) <= 2, cut


def test_single_compact_domain_is_not_split():
    a, _ = _blocks([150])
    domains = split_by_conductance(a, threshold=0.1, min_size=40)
    assert len(domains) == 1


def test_three_domains_are_found_recursively():
    a, label = _blocks([70, 90, 60])
    domains = split_by_conductance(a, threshold=0.1, min_size=40)
    assert len(domains) == 3
    found = sorted(sorted(d['residues'])[0] for d in domains)
    assert found == [0, 70, 160]
    for d in domains:
        assert len(set(label[d['residues']])) == 1  # each domain is one block


def test_forced_number_of_parts():
    from pdb_topology.conductance_domains import split_into
    a, label = _blocks([70, 90, 60])
    for n in (1, 2, 3):
        parts = split_into(a, n, min_size=40)
        assert len(parts) == n
    three = split_into(a, 3, min_size=40)
    assert sorted(min(d['residues']) for d in three) == [0, 70, 160]


def test_measured_rate_comes_from_the_calibration_table():
    from pdb_topology.conductance_domains import measured_rate, CALIBRATION
    upper, rate, n = CALIBRATION[0]
    assert measured_rate(upper / 2) == (rate, n)
    assert measured_rate(10.0) is None  # beyond the measured range


def test_loop_mask_forbids_cuts_inside_elements():
    from types import SimpleNamespace
    from pdb_topology.conductance_domains import loop_mask
    residues = [SimpleNamespace(id=(' ', r, ' ')) for r in range(1, 21)]
    ss = [SimpleNamespace(ss_type='H', start=3, end=8), SimpleNamespace(ss_type='E', start=12, end=15)]
    allowed = loop_mask(ss, residues)
    assert len(allowed) == 21
    # gap before residue index p; residues 3..8 are indices 2..7, so gaps 3..7 are inside the helix
    assert not allowed[3:8].any()
    assert allowed[2] and allowed[8]       # gaps at the helix ends are loops
    assert not allowed[12:15].any() and allowed[11] and allowed[15]
