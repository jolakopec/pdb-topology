"""The app must not send anything over the network unless explicitly asked."""
import sys

import pytest
import requests

from pdb_topology import cli

PDB = 'test_data/1MBN.pdb'  # has DBREF -> UniProt accession


def _run(monkeypatch, tmp_path, *flags):
    monkeypatch.setattr(sys, 'argv', ['pdb-topology', PDB, '-o', str(tmp_path / 'out.png'), *flags])
    return cli.main()


@pytest.fixture
def record_requests(monkeypatch):
    calls = []

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {'features': []}

    def fake_get(url, *a, **kw):
        calls.append(url)
        return _Resp()

    monkeypatch.setattr(requests, 'get', fake_get)
    return calls


def test_domains_flag_stays_offline(monkeypatch, tmp_path, record_requests):
    _run(monkeypatch, tmp_path, '--domains', '--num-domains', '1')
    assert record_requests == [], f"network used without being asked: {record_requests}"


def test_online_domains_announces_before_sending(monkeypatch, tmp_path, record_requests, capsys):
    _run(monkeypatch, tmp_path, '--online-domains')
    err = capsys.readouterr().err
    assert record_requests, "--online-domains should query UniProt"
    assert 'UniProt' in err and 'rest.uniprot.org' in err, err
