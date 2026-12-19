"""Pairwise orientation of elements, and helix bundles.

Two structures can have the same elements and the same neighbours but hold them
at different angles, so orientation is measured per contacting pair: the angle
between element axes, classified parallel / antiparallel / crossing. This
follows the tableau idea of Kamat & Lesk (2007) Proteins 66:869-876,
doi:10.1002/prot.21241.
"""
import numpy as np
import pytest

from pdb_topology.topology_features import extract_features

BENCH = 'test_data/benchmark'


@pytest.fixture(scope='module')
def tim():
    return extract_features(f'{BENCH}/1TIM.pdb')


def test_every_orientation_has_an_angle_and_a_class(tim):
    assert tim['orientations']
    for entry in tim['orientations']:
        assert 0.0 <= entry['angle'] <= 180.0
        assert entry['class'] in ('parallel', 'antiparallel', 'crossing')
        assert entry['i'] < entry['j']


def test_strand_orientation_agrees_with_dssp_pairing(tim):
    """Where DSSP calls two strands parallel, the measured angle must agree."""
    classes = {(e['i'], e['j']): e['class'] for e in tim['orientations']}
    checked = 0
    for pair in tim['pairs']:
        measured = classes.get((pair['i'], pair['j']))
        if measured is None or measured == 'crossing':
            continue
        assert measured == pair['orientation'], (pair, measured)
        checked += 1
    assert checked >= 5, f'only {checked} strand pairs compared'


def test_orientation_is_unchanged_by_rotating_the_whole_structure(tmp_path):
    """Orientation is a property of the fold, not of how the file is oriented."""
    from Bio.PDB import PDBIO, PDBParser

    structure = PDBParser(QUIET=True).get_structure('x', f'{BENCH}/1GKY.pdb')
    angle = np.deg2rad(37.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                         [np.sin(angle), np.cos(angle), 0.0],
                         [0.0, 0.0, 1.0]])
    for atom in structure.get_atoms():
        atom.set_coord(rotation @ np.asarray(atom.coord) + np.array([13.0, -7.0, 4.0]))
    rotated = tmp_path / 'rotated.pdb'
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(rotated))

    original = extract_features(f'{BENCH}/1GKY.pdb')
    moved = extract_features(rotated)
    before = {(e['i'], e['j']): e['class'] for e in original['orientations']}
    after = {(e['i'], e['j']): e['class'] for e in moved['orientations']}
    assert before == after
    for key in before:
        assert original['orientations'][0]['angle'] == pytest.approx(
            moved['orientations'][0]['angle'], abs=0.5)


def test_bundle_members_are_helices_only(tim):
    helices = {e['index'] for e in tim['elements'] if e['type'] == 'H'}
    for bundle in tim['bundles']:
        assert set(bundle['helices']) <= helices
