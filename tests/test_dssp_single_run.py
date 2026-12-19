"""DSSP must run once per structure, and give the same answer as before.

Secondary structure used to come from Biopython's DSSP wrapper while the sheet
model ran mkdssp a second time. Both now share one classic-format run, so these
tests pin down that the assignment is unchanged and the run is not repeated.
"""
import glob
import warnings

import pytest
from Bio.PDB import DSSP

from pdb_topology import parser as parser_module
from pdb_topology.parser import ProteinStructure
from pdb_topology.topology_features import extract_features

FILES = sorted(glob.glob('test_data/benchmark/*.pdb'))[:8]


def _simplify(code):
    return 'H' if code == 'H' else ('E' if code == 'E' else 'C')


@pytest.mark.parametrize('path', FILES)
def test_assignment_matches_biopython_dssp(path):
    """Per residue, our parse of the classic output equals Biopython's DSSP."""
    protein = ProteinStructure(path)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        biopython = dict(protein._run_dssp(DSSP, 'mkdssp'))

    ours = protein.dssp_secondary_structure()
    assert ours, 'no secondary structure parsed'
    compared = 0
    for key, value in biopython.items():
        chain, (_, resseq, icode) = key[0], key[1]
        lookup = ours.get((chain, resseq, icode if icode.strip() else ' '))
        if lookup is None:
            continue
        compared += 1
        assert lookup == _simplify(value[2]), (path, key, lookup, value[2])
    assert compared > 20, f'{path}: only {compared} residues compared'


def test_dssp_runs_only_once_per_structure(monkeypatch):
    calls = []
    original = parser_module.subprocess.run

    def counting_run(cmd, *args, **kwargs):
        if any('dssp' in str(part) for part in cmd):
            calls.append(cmd)
        return original(cmd, *args, **kwargs)

    monkeypatch.setattr(parser_module.subprocess, 'run', counting_run)
    extract_features('test_data/1MBN.pdb')
    assert len(calls) == 1, f'DSSP ran {len(calls)} times: {calls}'


def test_regions_are_unchanged_for_a_known_structure():
    protein = ProteinStructure('test_data/1MBN.pdb')
    ss = [s for s in protein.get_secondary_structures('A') if s.ss_type in ('H', 'E')]
    assert len(ss) == 9
    assert all(s.ss_type == 'H' for s in ss)
    assert ss[0].start == 4 and ss[-1].end == 149
