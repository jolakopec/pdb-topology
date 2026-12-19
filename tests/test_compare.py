"""Pairwise topology comparison.

No single built-in score: every property is reported separately so users can
choose or combine them. Tests therefore check each property behaves sensibly,
not that one ranking is correct.
"""
import json

import pytest

from pdb_topology.compare import compare_features, compare_set
from pdb_topology.topology_features import extract_features

BENCH = 'test_data/benchmark'


@pytest.fixture(scope='module')
def tim():
    return extract_features(f'{BENCH}/1TIM.pdb')


@pytest.fixture(scope='module')
def lyz():
    return extract_features(f'{BENCH}/1LYZ.pdb')


def test_identical_structures_differ_in_nothing(tim):
    result = compare_features(tim, tim)
    assert result['properties'], 'expected several comparison properties'
    for name, value in result['properties'].items():
        assert value == 0.0, f'{name} should be 0 for identical input, got {value}'
    assert result['differences'] == []


def test_comparison_is_symmetric(tim, lyz):
    forward = compare_features(tim, lyz)['properties']
    backward = compare_features(lyz, tim)['properties']
    for name in forward:
        assert forward[name] == pytest.approx(backward[name]), name


def test_different_folds_differ_in_several_properties(tim, lyz):
    props = compare_features(tim, lyz)['properties']
    assert sum(v > 0 for v in props.values()) >= 3, props
    assert all(0.0 <= v <= 1.0 for v in props.values()), props


def test_properties_are_documented(tim, lyz):
    result = compare_features(tim, lyz)
    assert set(result['properties']) == set(result['property_descriptions'])


def test_differences_are_human_readable(tim, lyz):
    diffs = compare_features(tim, lyz)['differences']
    assert diffs and all(isinstance(d, str) and d.strip() for d in diffs)


def test_element_matching_survives_renumbering(tim):
    """Renumbering residues must not change topology properties."""
    shifted = json.loads(json.dumps(tim))
    for element in shifted['elements']:
        element['start'] += 1000
        element['end'] += 1000
    props = compare_features(tim, shifted)['properties']
    for name, value in props.items():
        if name != 'boundary_shift':
            assert value == 0.0, f'{name} changed under renumbering: {value}'


def test_deleting_an_element_is_detected(tim):
    fewer = json.loads(json.dumps(tim))
    fewer['elements'] = fewer['elements'][:-1]
    fewer['ss_string'] = fewer['ss_string'][:-1]
    fewer['n_elements'] -= 1
    fewer['composition'] = {'H': fewer['ss_string'].count('H'), 'E': fewer['ss_string'].count('E')}
    props = compare_features(tim, fewer)['properties']
    assert props['element_count'] > 0
    assert any('element' in d.lower() for d in compare_features(tim, fewer)['differences'])


def test_compare_set_returns_one_matrix_per_property(tim, lyz):
    result = compare_set({'tim': tim, 'lyz': lyz})
    assert result['names'] == ['lyz', 'tim']
    for name, matrix in result['matrices'].items():
        assert len(matrix) == 2 and len(matrix[0]) == 2, name
        assert matrix[0][0] == 0.0 and matrix[1][1] == 0.0, name
        assert matrix[0][1] == pytest.approx(matrix[1][0]), name
    assert json.dumps(result)


def test_within_class_designs_are_closer_than_between_class():
    """Two nanobodies should share more topology than a nanobody and a helical design."""
    meta_path = 'test_data/designs_rbx1/designs.json'
    try:
        meta = json.load(open(meta_path))
    except FileNotFoundError:
        pytest.skip('design structures not downloaded')
    picks = {}
    for d in meta['designs']:
        cls = d.get('design_class')
        if cls in ('Nanobody', 'Miniprotein') and d.get('file'):
            picks.setdefault(cls, []).append(d['file'])
    if len(picks.get('Nanobody', [])) < 2 or not picks.get('Miniprotein'):
        pytest.skip('not enough designs downloaded')

    nb1, nb2 = (extract_features(p) for p in picks['Nanobody'][:2])
    mini = extract_features(picks['Miniprotein'][0])
    within = compare_features(nb1, nb2)['properties']
    between = compare_features(nb1, mini)['properties']
    assert within['ss_string'] < between['ss_string']
    assert within['sheet_sizes'] < between['sheet_sizes']


def test_orientation_and_bundle_properties_exist(tim, lyz):
    props = compare_features(tim, lyz)['properties']
    for name in ('packing_orientation', 'bundle_sizes'):
        assert name in props, props.keys()
    assert compare_features(tim, tim)['properties']['packing_orientation'] == 0.0


def test_similar_sheet_sizes_are_not_maximally_different():
    """A 7-strand sheet and a 6-strand sheet are nearly the same sheet."""
    from pdb_topology.compare import _size_distance
    near = _size_distance([3, 7], [5, 6])
    far = _size_distance([3, 7], [1, 1])
    assert 0 < near < 0.5, near
    assert far > near, (near, far)
    assert _size_distance([4, 7], [4, 7]) == 0.0


def test_orientation_change_is_detected(tim):
    """Flipping a pair from parallel to antiparallel must show up."""
    flipped = json.loads(json.dumps(tim))
    changed = 0
    for entry in flipped['orientations']:
        if entry['class'] == 'parallel':
            entry['class'] = 'antiparallel'
            entry['angle'] = 180.0 - entry['angle']
            changed += 1
    assert changed, 'no parallel pairs to flip'
    assert compare_features(tim, flipped)['properties']['packing_orientation'] > 0
