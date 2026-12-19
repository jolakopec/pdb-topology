"""Download ESMFold structures for a ProteinBase design-competition collection.

This is a BENCHMARK helper, not part of the app: pdb-topology itself never
downloads anything. Run this once to put .cif files in a local folder, then
point the app at that folder.

Input:  the collection CSV exported from proteinbase.com (columns: id, name,
        sequence, author, designMethod, evaluations)
Output: <out>/structures/<design-id>.cif  and  <out>/designs.json with one
        record per design (labels aggregated from the CSV evaluations).

Usage:
  python scripts/fetch_design_competition.py --csv <file.csv> --out test_data/designs_rbx1
  (add --limit N to fetch a subset first)
"""
import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path


def aggregate(evaluations):
    """One record per design from its (replicated) evaluation entries."""
    rec = {'structure_url': None, 'binding_replicates': [], 'binding_strength': [],
           'expressed': [], 'plddt': None, 'design_class': None,
           'molecular_weight': None, 'proteinmpnn_score': None}
    for e in evaluations:
        metric, value = e.get('metric'), e.get('value')
        if metric == 'esmfold_structure_prediction' and isinstance(value, dict):
            rec['structure_url'] = value.get('url')
        elif metric == 'binding':
            rec['binding_replicates'].append(value)
        elif metric == 'binding_strength' and value not in (None, 'None'):
            rec['binding_strength'].append(value)
        elif metric == 'expressed':
            rec['expressed'].append(value)
        elif metric == 'esmfold_plddt':
            rec['plddt'] = value
        elif metric == 'design_class':
            rec['design_class'] = value
        elif metric == 'molecular_weight':
            rec['molecular_weight'] = value
        elif metric == 'proteinmpnn_score':
            rec['proteinmpnn_score'] = value
    rec['binds'] = any(v is True for v in rec['binding_replicates'])
    rec['expressed_any'] = any(v is True for v in rec['expressed'])
    rec['binding_strength'] = Counter(rec['binding_strength']).most_common(1)[0][0] if rec['binding_strength'] else None
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--csv', required=True, type=Path, help='collection CSV exported from proteinbase.com')
    ap.add_argument('--out', required=True, type=Path, help='output directory (keep it out of git)')
    ap.add_argument('--limit', type=int, help='only fetch the first N designs with a structure')
    ap.add_argument('--delay', type=float, default=0.5, help='seconds between downloads (default 0.5)')
    args = ap.parse_args()

    rows = list(csv.DictReader(args.csv.open(encoding='utf-8-sig')))
    designs = []
    for r in rows:
        rec = aggregate(json.loads(r['evaluations'] or '[]'))
        rec.update(id=r['id'], name=r['name'], sequence=r['sequence'], length=len(r['sequence']),
                   author=r['author'], design_method=r['designMethod'] or None)
        designs.append(rec)

    with_structure = [d for d in designs if d['structure_url']]
    if args.limit:
        with_structure = with_structure[:args.limit]

    struct_dir = args.out / 'structures'
    struct_dir.mkdir(parents=True, exist_ok=True)
    hosts = sorted({d['structure_url'].split('/')[2] for d in with_structure})
    print(f"{len(designs)} designs in CSV, {len(with_structure)} to download")
    print(f"Network: downloading .cif files from {', '.join(hosts)} into {struct_dir}")

    ok = 0
    for i, d in enumerate(with_structure, 1):
        dest = struct_dir / f"{d['id']}.cif"
        d['file'] = str(dest)
        if dest.exists() and dest.stat().st_size > 0:
            ok += 1
            continue
        try:
            with urllib.request.urlopen(d['structure_url'], timeout=60) as resp:
                dest.write_bytes(resp.read())
            ok += 1
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"  failed {d['id']}: {exc}", file=sys.stderr)
            d['file'] = None
        if i % 25 == 0:
            print(f"  {i}/{len(with_structure)}")
        time.sleep(args.delay)

    meta = {'source_csv': str(args.csv), 'fetched': time.strftime('%Y-%m-%d'),
            'n_designs': len(designs), 'n_structures': ok, 'designs': with_structure}
    (args.out / 'designs.json').write_text(json.dumps(meta, indent=1))
    print(f"{ok} structures in {struct_dir}; metadata in {args.out / 'designs.json'}")
    print('Label summary:', dict(Counter(d['design_class'] for d in with_structure)),
          '| binders:', sum(d['binds'] for d in with_structure))


if __name__ == '__main__':
    main()
