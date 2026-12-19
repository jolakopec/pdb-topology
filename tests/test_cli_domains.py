"""`pdb-topology --domains`: conductance-based domains, always a PNG, honest about doubt.

Uncertain splits (conductance >= CERTAIN_BELOW) still produce a diagram, but the
terminal says the boundaries are uncertain and prints a ready-to-edit
--manual-domains string so the user can supply better ones.
"""
import re
import subprocess
import sys

import pytest

BENCH = 'test_data/benchmark'


def _run(pdb, tmp_path, *extra):
    out = tmp_path / 'out.png'
    r = subprocess.run([sys.executable, '-m', 'pdb_topology.cli', f'{BENCH}/{pdb}.pdb',
                        '-o', str(out), '--domains', *extra],
                       capture_output=True, text=True)
    return r, out, r.stdout + r.stderr


def test_clear_two_domain_chain_is_split_without_warning(tmp_path):
    """1IGT chain A is an antibody light chain: V and C Ig domains."""
    r, out, text = _run('1IGT', tmp_path)
    assert r.returncode == 0, text
    assert out.exists()
    assert 'Domains: 2' in text
    assert re.search(r'conductance 0\.0\d\d', text)
    assert 'uncertain' not in text.lower()


def test_uncertain_split_still_draws_and_asks_for_boundaries(tmp_path):
    """1TIM is one domain; the splits found are weak, so the user is asked."""
    r, out, text = _run('1TIM', tmp_path)
    assert r.returncode == 0, text
    assert out.exists()
    assert 'uncertain' in text.lower()
    suggestion = re.search(r'--manual-domains "([^"]+)"', text)
    assert suggestion, text
    assert re.fullmatch(r'[A-Z]:\d+-\d+(,[A-Z]:\d+-\d+)*', suggestion.group(1))


def test_single_domain_chain_is_not_split(tmp_path):
    r, out, text = _run('1MBN', tmp_path)
    assert r.returncode == 0, text
    assert out.exists()
    assert 'Domains: 1' in text
    assert 'uncertain' not in text.lower()


def test_forced_domain_count(tmp_path):
    r, out, text = _run('1IGT', tmp_path, '--num-domains', '3')
    assert r.returncode == 0, text
    assert out.exists()
    assert 'Domains: 3' in text


def test_no_confidence_label_is_printed(tmp_path):
    _, _, text = _run('1TIM', tmp_path)
    assert not re.search(r'(high|medium|low) confidence|confidence:', text, re.IGNORECASE)


def test_domain_threshold_option_changes_the_split(tmp_path):
    """3PFK splits at conductance 0.065: kept at the default 0.08, not made at 0.06."""
    _, _, default = _run('3PFK', tmp_path)
    assert 'Domains: 2' in default
    r, out, text = _run('3PFK', tmp_path, '--domain-threshold', '0.06')
    assert r.returncode == 0, text
    assert out.exists()
    assert 'Domains: 1' in text
    assert 'threshold 0.06' in text


def test_domain_threshold_is_documented_in_help():
    r = subprocess.run([sys.executable, '-m', 'pdb_topology.cli', '--help'],
                       capture_output=True, text=True)
    help_text = ' '.join(r.stdout.split())
    assert '--domain-threshold' in help_text
    assert 'default: 0.08' in help_text


@pytest.mark.parametrize('value', ['0', '-0.1', '1.5', 'abc'])
def test_domain_threshold_rejects_values_outside_0_to_1(value, tmp_path):
    r, out, text = _run('1MBN', tmp_path, '--domain-threshold', value)
    assert r.returncode == 2, text
    assert not out.exists()
