"""--manual-domains must accept every range a PDB file or our own suggestion can contain.

Found by scripts/eval_layout.py (2026-10-21):
* author numbering can start below 1 (expression tags): CATH gives 2J5B A as
  -3-213, i.e. residues -3 to 213
* a range can be a single residue: CATH 6MVU A 762-762; the conductance split
  of design misty-moth-leaf ends a segment at 230-230, so the --manual-domains
  string printed for the user to edit would be rejected when pasted back
"""
import pytest

from pdb_topology.cli import parse_manual_domains


@pytest.mark.parametrize('text,ranges', [
    ('A:-3-213', [(-3, 213)]),
    ('A:-12--1,B:0-90', [(-12, -1)]),
    ('A:1-100,A:762-762', [(1, 100), (762, 762)]),
    ('1-100', [(1, 100)]),
])
def test_range_forms(text, ranges):
    domains = parse_manual_domains(text, 'A')
    assert domains[0].ranges == ranges


@pytest.mark.parametrize('text', ['A:100-1', 'A:1-', 'A:x-10', 'A:-3'])
def test_invalid_ranges_are_still_rejected(text):
    with pytest.raises(ValueError):
        parse_manual_domains(text, 'A')
