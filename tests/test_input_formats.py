"""The CLI must handle structures that do not come straight from RCSB/PDBe.

Designed proteins, AlphaFold/ColabFold models and modelling tools often have
no header records, blank chain IDs, or use mmCIF.
"""
import subprocess
import sys
from pathlib import Path

import pytest
from Bio.PDB import MMCIFIO, PDBParser

SRC = Path('test_data/1MBN.pdb')
ATOM_LINES = [l for l in SRC.read_text().splitlines() if l.startswith(('ATOM', 'HETATM', 'TER'))]


def _write(tmp_path, name, lines):
    p = tmp_path / name
    p.write_text('\n'.join(lines) + '\nEND\n')
    return p


def _run(path, tmp_path):
    out = tmp_path / 'out.png'
    r = subprocess.run([sys.executable, '-m', 'pdb_topology.cli', str(path), '-o', str(out)],
                       capture_output=True, text=True)
    return r, out


def test_coordinates_only_file(tmp_path):
    r, out = _run(_write(tmp_path, 'atoms.pdb', ATOM_LINES), tmp_path)
    assert r.returncode == 0 and out.exists(), r.stdout + r.stderr


def test_blank_chain_id(tmp_path):
    lines = [l[:21] + ' ' + l[22:] if l.startswith(('ATOM', 'HETATM')) else l for l in ATOM_LINES]
    r, out = _run(_write(tmp_path, 'blank.pdb', lines), tmp_path)
    assert r.returncode == 0 and out.exists(), r.stdout + r.stderr


def test_mmcif_input(tmp_path):
    io = MMCIFIO()
    io.set_structure(PDBParser(QUIET=True).get_structure('x', SRC))
    cif = tmp_path / 'model.cif'
    io.save(str(cif))
    r, out = _run(cif, tmp_path)
    assert r.returncode == 0 and out.exists(), r.stdout + r.stderr
    assert 'Secondary structures: 19 regions' in r.stdout, r.stdout


def test_ca_only_gives_clear_error(tmp_path):
    lines = [l for l in ATOM_LINES if l.startswith('ATOM') and l[12:16] == ' CA ']
    r, _ = _run(_write(tmp_path, 'ca.pdb', lines), tmp_path)
    msg = (r.stdout + r.stderr).lower()
    assert r.returncode != 0
    assert 'traceback' not in msg, msg
    assert 'backbone' in msg, f"error should explain that full backbone atoms are needed:\n{msg}"


def test_mmcif_with_forced_domain_count(tmp_path):
    io = MMCIFIO()
    io.set_structure(PDBParser(QUIET=True).get_structure('x', SRC))
    cif = tmp_path / 'model.cif'
    io.save(str(cif))
    out = tmp_path / 'out.png'
    r = subprocess.run([sys.executable, '-m', 'pdb_topology.cli', str(cif), '--domains',
                        '--num-domains', '2', '-o', str(out)], capture_output=True, text=True)
    assert r.returncode == 0 and out.exists(), r.stdout + r.stderr


def _strip_cif_field(src_cif, dest_cif, field):
    """Remove one _atom_site column from a loop_ mmCIF (as ESMFold output omits occupancy)."""
    lines = src_cif.read_text().splitlines()
    headers = [i for i, l in enumerate(lines) if l.strip().startswith('_atom_site.')]
    names = [lines[i].strip() for i in headers]
    col = names.index(f'_atom_site.{field}')
    out, drop = [], set(headers[col:col + 1])
    for i, line in enumerate(lines):
        if i in drop:
            continue
        if line.startswith(('ATOM', 'HETATM')):
            parts = line.split()
            if len(parts) == len(names):
                parts.pop(col)
                line = ' '.join(parts)
        out.append(line)
    dest_cif.write_text('\n'.join(out) + '\n')


def test_mmcif_without_occupancy_column(tmp_path):
    """ESMFold/ColabFold mmCIF files omit _atom_site.occupancy."""
    full = tmp_path / 'full.cif'
    io = MMCIFIO()
    io.set_structure(PDBParser(QUIET=True).get_structure('x', SRC))
    io.save(str(full))
    stripped = tmp_path / 'no_occupancy.cif'
    _strip_cif_field(full, stripped, 'occupancy')
    assert '_atom_site.occupancy' not in stripped.read_text()

    r, out = _run(stripped, tmp_path)
    assert r.returncode == 0 and out.exists(), r.stdout + r.stderr
    assert 'Secondary structures: 19 regions' in r.stdout, r.stdout
