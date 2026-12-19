"""Which helices pack against which, and how.

Helices have no backbone H-bonds to each other (all their NH/CO groups bond
within the helix), so packing is decided by side-chain contact: the fraction of
the shorter helix's residues with a heavy atom within 4.5 A of the other helix,
together with the distance between fitted helix axes. The angle between axes
then classifies the packing (parallel / antiparallel / crossing).

Reference structures (tests/data/folds, see FOLD_DEFINITIONS.md):
  2MHR myohemerythrin, SCOPe a.24 four-helical up-and-down bundle
  4UOS designed four-helix bundle (Huang et al. 2014, doi:10.1126/science.1257481)
  2A3D alpha3D, designed single-chain three-helix bundle
  1ENH engrailed homeodomain: helix 3 crosses the H1/H2 pair (not a bundle)
  1N0R 4ANK, designed ankyrin repeat protein, four repeats of two helices
"""
import numpy as np
import pytest

from pdb_topology.topology_features import extract_features, helix_axis

DATA = 'tests/data/folds'


def _features(pdb):
    return extract_features(f'{DATA}/{pdb}.pdb', chain='A')


def _helices(features):
    """Element indices of the helices, in sequence order (H1, H2, ...)."""
    return [e['index'] for e in features['elements'] if e['type'] == 'H']


def _packing(features):
    """{(n, m): entry} keyed by helix numbers (1-based, n < m) for packed pairs."""
    number = {idx: n + 1 for n, idx in enumerate(_helices(features))}
    return {(number[p['i']], number[p['j']]): p
            for p in features['helix_packing'] if p['packed']}


def _bundles(features):
    number = {idx: n + 1 for n, idx in enumerate(_helices(features))}
    return sorted(sorted(number[h] for h in b['helices']) for b in features['bundles'])


def _ideal_helix(n=20, direction=(1.0, 2.0, 2.0), start=(5.0, -3.0, 7.0)):
    """C-alpha trace of an ideal alpha-helix: radius 2.3 A, rise 1.5 A, 100 deg/residue."""
    axis = np.asarray(direction) / np.linalg.norm(direction)
    u = np.cross(axis, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    t = np.arange(n)
    phi = np.radians(100.0) * t
    pts = (np.asarray(start) + np.outer(1.5 * t, axis)
           + 2.3 * (np.outer(np.cos(phi), u) + np.outer(np.sin(phi), v)))
    return pts, axis, np.asarray(start)


def test_fitted_axis_lies_on_the_true_helix_axis():
    pts, axis, start = _ideal_helix()
    a, b = helix_axis(pts)
    direction = (b - a) / np.linalg.norm(b - a)
    assert np.degrees(np.arccos(np.clip(direction @ axis, -1, 1))) < 2.0
    for end in (a, b):  # both ends of the fitted axis sit on the true axis
        offset = (end - start) - ((end - start) @ axis) * axis
        assert np.linalg.norm(offset) < 0.5


@pytest.mark.parametrize('pdb', ['2MHR', '4UOS'])
def test_four_helix_bundle_packs_sides_not_diagonals(pdb):
    features = _features(pdb)
    assert len(_helices(features)) == 4
    packed = _packing(features)
    assert set(packed) == {(1, 2), (2, 3), (3, 4), (1, 4)}, packed
    assert all(p['class'] == 'antiparallel' for p in packed.values()), packed
    assert _bundles(features) == [[1, 2, 3, 4]]


def test_three_helix_bundle_is_up_down_up():
    features = _features('2A3D')
    assert len(_helices(features)) == 3
    packed = _packing(features)
    assert set(packed) == {(1, 2), (2, 3), (1, 3)}, packed
    assert packed[(1, 2)]['class'] == 'antiparallel'
    assert packed[(2, 3)]['class'] == 'antiparallel'
    assert packed[(1, 3)]['class'] == 'parallel'
    assert _bundles(features) == [[1, 2, 3]]


def test_homeodomain_helix3_crosses_and_is_not_in_the_bundle():
    features = _features('1ENH')
    assert len(_helices(features)) == 3
    packed = _packing(features)
    assert packed[(1, 2)]['class'] == 'antiparallel'
    assert packed[(1, 3)]['class'] == 'crossing', packed[(1, 3)]
    assert packed[(2, 3)]['class'] == 'crossing', packed[(2, 3)]
    assert _bundles(features) == [[1, 2]]


@pytest.fixture(scope='module')
def ankyrin():
    features = _features('1N0R')
    assert len(_helices(features)) == 8  # four repeats x two helices
    return features


def _repeat(helix):
    return (helix - 1) // 2  # helices 1-2 -> repeat 0, 3-4 -> repeat 1, ...


def test_ankyrin_repeats_two_apart_never_pack(ankyrin):
    for n, m in _packing(ankyrin):
        assert abs(_repeat(n) - _repeat(m)) <= 1, (n, m)


def test_ankyrin_helices_within_a_repeat_pack_antiparallel(ankyrin):
    packed = _packing(ankyrin)
    for first in (1, 3, 5, 7):
        assert packed[(first, first + 1)]['class'] == 'antiparallel'


def test_ankyrin_repeats_stack_parallel(ankyrin):
    """Helix k of repeat i packs parallel against helix k of repeat i+1."""
    packed = _packing(ankyrin)
    for n in range(1, 7):
        assert packed[(n, n + 2)]['class'] == 'parallel', (n, n + 2)


def test_packing_entries_report_their_geometry():
    for p in _features('2MHR')['helix_packing']:
        assert set(p) >= {'i', 'j', 'contact_fraction', 'axis_distance', 'angle', 'class', 'packed'}
        assert p['i'] < p['j']
        assert 0.0 <= p['contact_fraction'] <= 1.0
        assert 0.0 <= p['angle'] <= 180.0
