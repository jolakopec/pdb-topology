"""Per-structure topology features (the input to topology comparison).

Facts used as truth:
  * TIM barrel (1TIM): 8 parallel strands forming one closed sheet.
  * Immunoglobulin fold (nanobody designs): beta sandwich, strands only.
  * Crossover connections are overwhelmingly right-handed -- 83 of 85 in
    Richardson (1976) PNAS 73:2619-2623, doi:10.1073/pnas.73.8.2619.
"""
import json

import pytest

from pdb_topology.topology_features import extract_features

BENCH = 'test_data/benchmark'


@pytest.fixture(scope='module')
def tim():
    return extract_features(f'{BENCH}/1TIM.pdb')


def test_elements_are_ordered_and_consistent(tim):
    elements = tim['elements']
    assert elements
    assert all(e['type'] in ('H', 'E') for e in elements)
    assert all(e['start'] <= e['end'] for e in elements)
    starts = [e['start'] for e in elements]
    assert starts == sorted(starts), 'elements must be in sequence order'
    assert [e['index'] for e in elements] == list(range(len(elements)))


def test_ss_string_matches_elements(tim):
    assert tim['ss_string'] == ''.join(e['type'] for e in tim['elements'])
    assert tim['composition']['H'] == tim['ss_string'].count('H')
    assert tim['composition']['E'] == tim['ss_string'].count('E')


def test_tim_barrel_is_one_closed_parallel_sheet(tim):
    barrel = max(tim['sheets'], key=lambda s: s['size'])
    assert barrel['size'] == 8
    assert barrel['closed'] is True
    inside = [p for p in tim['pairs']
              if p['i'] in barrel['strands'] and p['j'] in barrel['strands']]
    assert inside and all(p['orientation'] == 'parallel' for p in inside)


def test_tim_barrel_crossovers_are_right_handed(tim):
    hands = [c['handedness'] for c in tim['crossovers']]
    assert len(hands) >= 6, f'expected crossovers in a TIM barrel, got {len(hands)}'
    assert all(h == 'right' for h in hands), hands


@pytest.mark.parametrize('pdb', ['1TIM', '1GKY', '3PFK', '1RHD', '1HCL'])
def test_right_handed_crossovers_dominate(pdb):
    """Richardson 1976: 83/85 right-handed. Allow a little slack for predictions."""
    features = extract_features(f'{BENCH}/{pdb}.pdb')
    hands = [c['handedness'] for c in features['crossovers']]
    if not hands:
        pytest.skip(f'{pdb} has no crossover connections')
    right = hands.count('right')
    assert right / len(hands) >= 0.8, f'{pdb}: {right}/{len(hands)} right-handed'


def test_features_are_json_serialisable_and_deterministic(tim):
    once = json.dumps(tim, sort_keys=True)
    twice = json.dumps(extract_features(f'{BENCH}/1TIM.pdb'), sort_keys=True)
    assert once == twice


def test_contacts_are_symmetric_and_bounded(tim):
    for c in tim['contacts']:
        assert c['i'] < c['j']
        assert 0.0 < c['weight'] <= 1.0


def test_metadata_describes_the_chain(tim):
    assert tim['chain']
    assert tim['n_residues'] > 200
    assert tim['n_elements'] == len(tim['elements'])


def test_handedness_flips_when_the_connection_is_mirrored():
    """Chirality must be detected, not assumed: a mirrored loop reverses it."""
    import numpy as np
    from pdb_topology.parser import SecondaryStructure
    from pdb_topology.sheets import Sheet, SheetModel, StrandPair
    from pdb_topology.topology_features import _crossovers

    # Two parallel strands along +z, side by side along +x, joined by a loop.
    ss_list = [SecondaryStructure('E', 1, 4, 'A'), SecondaryStructure('E', 11, 14, 'A')]
    model = SheetModel(pairs=[StrandPair(0, 1, 'parallel', 3)],
                       sheets=[Sheet(strands=[0, 1], order=[0, 1], closed=False, bifurcated=False)],
                       direction={0: 1, 1: 1})

    def coords(loop_y):
        ca = {}
        for n, r in enumerate(range(1, 5)):
            ca[r] = np.array([0.0, 0.0, float(n) * 3.3])
        for n, r in enumerate(range(11, 15)):
            ca[r] = np.array([5.0, 0.0, float(n) * 3.3])
        for n, r in enumerate(range(5, 11)):  # connecting loop
            ca[r] = np.array([2.5, loop_y, 10.0 + n])
        return ca

    above = _crossovers(ss_list, model, coords(+8.0))
    below = _crossovers(ss_list, model, coords(-8.0))
    assert len(above) == 1 and len(below) == 1
    assert above[0]['handedness'] != below[0]['handedness'], (above, below)
    assert above[0]['chirality_value'] == pytest.approx(-below[0]['chirality_value'], rel=1e-6)
