"""`pdb-topology compare` accepts files, folders and a filename filter."""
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


@pytest.fixture(scope='module')
def folder(tmp_path_factory):
    d = tmp_path_factory.mktemp('designs')
    shutil.copy(A, d / 'nano-one.pdb')
    shutil.copy(B, d / 'nano-two.pdb')
    shutil.copy(A, d / 'mini-three.pdb')
    return d


def test_two_files_are_compared(tmp_path):
    out = tmp_path / 'r.json'
    r = _run(A, B, '--json', out)
    assert r.returncode == 0, r.stdout + r.stderr
    data = json.loads(out.read_text())
    assert len(data['names']) == 2
    assert set(data['matrices']) == set(data['property_descriptions'])


def test_folder_is_expanded(folder, tmp_path):
    out = tmp_path / 'r.json'
    r = _run(folder, '--json', out)
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(json.loads(out.read_text())['names']) == 3


def test_pattern_filters_filenames(folder, tmp_path):
    out = tmp_path / 'r.json'
    r = _run(folder, '--pattern', '*nano*', '--json', out)
    assert r.returncode == 0, r.stdout + r.stderr
    names = json.loads(out.read_text())['names']
    assert len(names) == 2 and all('nano' in n for n in names), names


def test_matrices_are_square_and_symmetric(tmp_path):
    out = tmp_path / 'r.json'
    _run(A, B, '--json', out)
    data = json.loads(out.read_text())
    for name, matrix in data['matrices'].items():
        assert len(matrix) == len(data['names'])
        assert matrix[0][1] == pytest.approx(matrix[1][0]), name


def test_needs_at_least_two_structures(tmp_path):
    r = _run(A, '--json', tmp_path / 'r.json')
    assert r.returncode != 0
    assert 'at least two' in (r.stdout + r.stderr).lower()


def test_summary_is_printed_without_json_flag():
    r = _run(A, B)
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'strand_pairing' in r.stdout


def test_plain_diagram_mode_still_works(tmp_path):
    """The compare subcommand must not break normal usage."""
    out = tmp_path / 'out.png'
    r = subprocess.run([sys.executable, '-m', 'pdb_topology.cli', str(A), '-o', str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0 and out.exists(), r.stdout + r.stderr


def test_cache_avoids_recomputing(tmp_path):
    """With --cache, a second run reuses stored features (so it works even if
    the file is no longer readable)."""
    a = tmp_path / 'one.pdb'
    b = tmp_path / 'two.pdb'
    shutil.copy(A, a)
    shutil.copy(B, b)
    cache = tmp_path / 'features.json'
    first = _run(a, b, '--cache', cache, '--json', tmp_path / 'r1.json')
    assert first.returncode == 0, first.stdout + first.stderr
    assert cache.exists()

    a.write_text('not a structure at all\n')
    second = _run(a, b, '--cache', cache, '--json', tmp_path / 'r2.json')
    assert second.returncode == 0, second.stdout + second.stderr
    assert json.loads((tmp_path / 'r1.json').read_text()) == \
           json.loads((tmp_path / 'r2.json').read_text())


def test_progress_is_reported_for_multiple_structures(tmp_path):
    r = _run(A, B)
    text = (r.stdout + r.stderr).lower()
    assert 'reading structures' in text, text
    assert '2/2' in text, text
