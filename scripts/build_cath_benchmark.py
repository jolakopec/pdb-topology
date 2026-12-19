"""Build a domain-count benchmark using only CATH data (no hand-entered labels).

Selection:
  * chains of CATH S35 representative domains (non-redundant at 35% identity)
  * X-ray, resolution <= MAX_RESOLUTION (CATH list column 12)
  * one chain per PDB entry
  * domain count = number of CATH domains on the chain (boundaries file)
  * PER_BIN chains for each of 1, 2, 3 and 4+ domains, random with fixed SEED
  * PDB-format file must be downloadable from RCSB; title recorded for checking

Inputs (download once from CATH, see test_data/cath/SOURCE.md):
  test_data/cath/cath-domain-list-S35.txt
  test_data/cath/cath-domain-boundaries-seqreschopping.txt
Output:
  test_data/benchmark_cath/<PDB>.pdb and benchmark.json

Network use: downloads public PDB entries from files.rcsb.org (sends PDB IDs only).
Run: docker compose run --rm --entrypoint python pdb-topology scripts/build_cath_benchmark.py
"""
import json
import random
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import date
from pathlib import Path

CATH_DIR = Path('test_data/cath')
OUT_DIR = Path(__import__('os').environ.get('CATH_OUT', 'test_data/benchmark_cath'))
SEED = int(__import__('os').environ.get('CATH_SEED', 42))
PER_BIN = 25
MAX_RESOLUTION = 2.5
BINS = (1, 2, 3, 4)  # 4 means "4 or more"


def read_chain_domains():
    for name in ('cath-domain-boundaries-seqreschopping.txt', 'cath-domain-list-S35.txt'):
        if not (CATH_DIR / name).exists():
            raise SystemExit(f'{CATH_DIR / name} not found. Download the CATH data first, see {CATH_DIR}/SOURCE.md')
    ranges = defaultdict(list)
    for line in open(CATH_DIR / 'cath-domain-boundaries-seqreschopping.txt'):
        dom, rng = line.split()
        ranges[dom[:5]].append(rng)
    return ranges


def read_candidate_chains():
    """Chains of S35 representative domains with good X-ray resolution."""
    best = {}
    for line in open(CATH_DIR / 'cath-domain-list-S35.txt'):
        if line.startswith('#') or not line.strip():
            continue
        cols = line.split()
        chain, resolution = cols[0][:5], float(cols[11])
        if resolution <= MAX_RESOLUTION and chain[4].isalnum():
            best[chain] = resolution
    return best


def download_pdb(pdb_id):
    out = OUT_DIR / f'{pdb_id}.pdb'
    if out.exists() and out.stat().st_size > 0:
        return out
    url = f'https://files.rcsb.org/download/{pdb_id}.pdb'
    try:
        data = urllib.request.urlopen(url, timeout=30).read()
    except urllib.error.URLError:
        return None  # e.g. large entries only available as mmCIF
    out.write_bytes(data)
    return out


def pdb_title(path):
    return ' '.join(l[10:80].strip() for l in open(path, errors='ignore') if l.startswith('TITLE'))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    domains = read_chain_domains()
    candidates = read_candidate_chains()

    by_bin = defaultdict(list)
    for chain, resolution in candidates.items():
        n = len(domains.get(chain, []))
        if n:
            by_bin[min(n, 4)].append((chain, resolution))

    rng = random.Random(SEED)
    selected, used_entries = [], set()
    for b in BINS:
        pool = sorted(by_bin[b])
        rng.shuffle(pool)
        picked = 0
        for chain, resolution in pool:
            if picked == PER_BIN:
                break
            pdb_id = chain[:4].upper()
            if pdb_id in used_entries:
                continue
            path = download_pdb(pdb_id)
            if path is None:
                continue
            used_entries.add(pdb_id)
            selected.append(dict(pdb_id=pdb_id, chain=chain[4], cath_domain_count=len(domains[chain]),
                                 cath_ranges_seqres=domains[chain], resolution=resolution,
                                 pdb_title=pdb_title(path), file=str(path)))
            picked += 1
        print(f'{b}{"+" if b == 4 else ""} domains: {picked} chains (pool {len(pool)})')

    meta = dict(built=str(date.today()), seed=SEED, per_bin=PER_BIN, max_resolution=MAX_RESOLUTION,
                source='CATH latest-release cath-classification-data (files dated 2025-01-13)',
                chains=selected)
    json.dump(meta, open(OUT_DIR / 'benchmark.json', 'w'), indent=1)
    print(f'wrote {OUT_DIR / "benchmark.json"} with {len(selected)} chains')


if __name__ == '__main__':
    main()
