"""PNG output for a comparison: opt-in, and only for a pair of structures."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

A = Path('test_data/1MBN.pdb')
B = Path('test_data/benchmark/1LYZ.pdb')


def _run(*args):
    return subprocess.run([sys.executable, '-m', 'pdb_topology.cli', 'compare', *map(str, args)],
                          capture_output=True, text=True)


def test_no_png_is_written_by_default(tmp_path):
    before = set(tmp_path.iterdir())
    r = _run(A, B, '--json', tmp_path / 'r.json')
    assert r.returncode == 0, r.stdout + r.stderr
    written = set(tmp_path.iterdir()) - before
    assert not any(p.suffix == '.png' for p in written), written


def test_png_is_written_when_asked(tmp_path):
    out = tmp_path / 'pair.png'
    r = _run(A, B, '--png', out)
    assert r.returncode == 0, r.stdout + r.stderr
    assert out.exists() and out.stat().st_size > 5000
    assert out.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'


def test_png_needs_exactly_two_structures(tmp_path):
    folder = tmp_path / 'many'
    folder.mkdir()
    for name in ('one.pdb', 'two.pdb', 'three.pdb'):
        shutil.copy(A if name != 'two.pdb' else B, folder / name)
    r = _run(folder, '--png', tmp_path / 'x.png')
    assert r.returncode != 0
    message = (r.stdout + r.stderr).lower()
    assert 'two' in message and 'png' in message, message


def test_alignment_is_reported_in_json(tmp_path):
    out = tmp_path / 'r.json'
    _run(A, B, '--json', out, '--reference', A)
    data = json.loads(out.read_text())
    entry = next(iter(data['comparisons'].values()))
    assert 'alignment' in entry
    assert all(len(pair) == 2 for pair in entry['alignment'])
