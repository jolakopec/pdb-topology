# CATH reference data

The benchmark scripts need these files from CATH. They are not committed (size,
about 45 MB). Download them once, from the repository root:

```bash
cd test_data/cath
B=https://download.cathdb.info/cath/releases/latest-release/cath-classification-data
for f in cath-domain-boundaries.txt cath-domain-boundaries-seqreschopping.txt \
         cath-domain-list-S35.txt README-cath-domain-boundaries-file-format.txt \
         README-cath-list-file-format.txt; do curl -fLO $B/$f; done
```

- `cath-domain-boundaries.txt`: domain boundaries, PDB (author) numbering. Used by `eval_conductance.py`, `eval_conductance_calibration.py` and `eval_layout.py`.
- `cath-domain-boundaries-seqreschopping.txt`: domain boundaries, SEQRES numbering. Used by `build_cath_benchmark.py`.
- `cath-domain-list-S35.txt`: S35 non-redundant domain representatives. Used by `build_cath_benchmark.py`.
- The two `README-*` files describe the file formats.

The chain lists used in the paper (`test_data/benchmark_cath*/benchmark.json`) are
committed, so the evaluation scripts do not need `build_cath_benchmark.py`; that
script is only for building a new sample. The files used for the reported results
were downloaded on 2026-10-12 (release files dated 2025-01-13); a later CATH
release may differ slightly.

CATH data must be cited in any publication that uses it (see the CATH website for
the current reference and licence).
