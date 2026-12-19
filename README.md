# pdb-topology

**Draw the fold.** Topology diagrams of proteins from PDB or mmCIF files, for experimental structures and predicted or designed models. Offline, rule-based, and tested on every diagram of two benchmarks.

<p align="center">
  <img src="docs/images/1igt.png" alt="Topology diagram of the immunoglobulin 1IGT" width="45%">
  <img src="docs/images/3pfk.png" alt="Topology diagram of phosphofructokinase 3PFK, two domains" width="45%">
</p>

A topology diagram shows how the helices and strands of a protein are connected and how its strands are arranged in sheets. Designers need to see, design by design, whether the intended fold is still there. A confidence score from a predictor does not say which strand has moved to another sheet.

## What it does

- **Draws the DSSP sheet model exactly.** Strands follow the order and direction DSSP gives them: neighbours are paired from the bridge partners, parallel or antiparallel by majority, closed sheets (barrels) are detected.
- **Follows explicit layout rules.** Links join elements top to top or bottom to bottom, and domains are drawn as rows. The rules are checked on every diagram of the benchmarks below.
- **Splits domains offline.** A graph-conductance criterion on the residue contact graph, or your own ranges with `--manual-domains`.
- **Compares topologies.** `pdb-topology compare` reports 13 properties separately. There is no combined score, because which property matters depends on your question.
- **Runs offline.** Nothing is sent over the network unless you ask for UniProt domains with `--online-domains`.

## Results

| | |
|---|---|
| Sheets drawn in DSSP order | all but 1 of 713 (200 CATH chains and 310 designed binders) |
| Layout | every diagram that could be checked reached the fewest possible compromises |
| Automatic domain count matched CATH (100 held-out chains) | **71%**, against 49% for chain length ÷ 120 |
| Designs flagged by `compare` | two nanobody designs with a different topology despite high predicted confidence |

The designed set is the 318 ESMFold models of the GEM x Adaptyv RBX1 Binder Design Competition. Reproduce the layout benchmark with `scripts/eval_layout.py`.

## Quick start (Docker)

Nothing needs to be installed on your computer apart from Docker. The image contains Python, all dependencies and DSSP (`mkdssp`).

```bash
docker compose build

# one diagram (./test_data is mounted at /data, the repo folder at /work)
docker compose run --rm pdb-topology /data/benchmark/1IGT.pdb -o /work/1igt.png
```

To use your own files, put them in a folder of the repo (it appears under `/work`) or change the mounts in `docker-compose.yml`.

### Without Docker

Python 3.10 or later (tested with 3.11) and DSSP 4 (`mkdssp`, for example `apt install dssp`; it needs the wwPDB `components.cif` and `mmcif_pdbx.dic` files, see the `Dockerfile`).

```bash
uv pip install -e .
pdb-topology protein.pdb -o topology.png
```

## Usage

```bash
pdb-topology <structure.pdb|.cif> -o <output.png> [options]
```

| Option | Meaning |
|---|---|
| `-c, --chain ID` | chain to draw (default: first chain) |
| `--style {modern,classic,pencil}` | drawing style |
| `--dpi N` | resolution (default 150) |
| `--domains` | split domains automatically, offline |
| `--manual-domains RANGES` | your own domains, for example `"Catalytic:1-394,CBS:395-551"`; repeat a name for a discontinuous domain |
| `--domain-threshold T` | expert setting for `--domains` (default 0.08, see below) |
| `--num-domains N` | force N domains |
| `--online-domains` | fetch domains from UniProt (**sends the UniProt accession** to rest.uniprot.org) |
| `--show-contacts`, `--contact-matrix` | overlay or plot contacts between elements |
| `--report` | write a Markdown report next to the PNG |

Run `pdb-topology --help` for all options.

```bash
pdb-topology protein.pdb -o topology.png -c A --style pencil
pdb-topology protein.pdb -o topology.png --domains
pdb-topology protein.pdb -o topology.png \
    --manual-domains "A:1-116,B:117-218,A:219-400,C:401-530"   # A is split by an inserted domain B
```

## Compare structures

```bash
pdb-topology compare design.cif model.cif --png diff.png      # stacked figure of both diagrams
pdb-topology compare designs/ --json result.json              # all against all
pdb-topology compare designs/ --reference design.cif          # every structure against one reference
pdb-topology compare designs/ --pattern '*nano*' --json nanobodies.json
```

Elements are matched by aligning the helix/strand strings of the two structures (Needleman–Wunsch), so insertions, deletions and different residue numbering are allowed. The 13 properties each go from 0 (identical) to 1: element count, helix/strand string, composition, sheet count, sheet sizes, strand pairing, pair orientation, strand order, crossover handedness, element contacts, packing orientation of contacting elements, helix-bundle sizes, and the shift of element boundaries along the sequence. Results are written as JSON.

## Domains

`--domains` cuts the chain where one part shares few residue contacts with the rest (heavy atoms within 4.5 Å). The *conductance* of a cut is the number of contacts across it divided by the number of contacts of the smaller side. Cuts are made only in loops, never inside a helix or strand, and a part must have at least 40 residues. A cut is made when its conductance is below the threshold. Cuts with conductance of 0.04 or more are reported as uncertain: the diagram is still drawn, and the terminal prints a `--manual-domains` string you can correct.

Held-out CATH sample (100 chains, 25 per domain count; the threshold was chosen on a separate sample):

| threshold | domain count exact | single-domain kept whole | boundary recall / precision |
|---|---|---|---|
| 0.06 | 62% | 24/25 | 57% / 84% |
| **0.08 (default)** | **71%** | 20/25 | 80% / 81% |
| baseline: length ÷ 120 | 49% | – | 28% / 27% |

Use `--domain-threshold 0.06` for single-domain designs. There is no confidence score: treat automatic boundaries as a suggestion, and use `--manual-domains` when you know the domains.

## Tests

```bash
docker compose run --rm --entrypoint pytest pdb-topology tests/
```

## Reproducing the benchmarks

The CATH reference files are not in the repository: download them first as described in [`test_data/cath/SOURCE.md`](test_data/cath/SOURCE.md). Each script has its `docker compose run` command at the top.

| Script | What it does |
|---|---|
| `scripts/build_cath_benchmark.py` | builds the CATH chain lists (`test_data/benchmark_cath*/benchmark.json`); structures are downloaded from the RCSB PDB |
| `scripts/fetch_design_competition.py` | downloads the designed structures of the GEM x Adaptyv RBX1 competition from ProteinBase |
| `scripts/eval_layout.py` | checks the layout rules on every diagram |
| `scripts/eval_conductance_calibration.py` | the domain table above (cuts in loops only, as the tool does), and the calibration of the conductance (needs `pip install -e ".[eval]"`, which the Docker image already has) |
| `scripts/eval_conductance.py` | the same comparison with cuts allowed anywhere (68% at 0.08) |
| `scripts/compare_design_class.py` | topology comparison within a class of designs |

Results are written to `test_data/experiments/` (not tracked by git).

## Limitations

- One chain per diagram.
- DSSP defines the secondary structure. If DSSP assigns a strand differently from another method, the diagram follows DSSP.
- Automatic domains are a suggestion. They can split a single-domain chain (the TIM barrel 1TIM is cut into three parts at the default threshold) or miss weak real splits.

## Citation

A preprint is in preparation. Until it is out, please cite the repository:

> Kopec J. *pdb-topology: topology diagrams for natural and designed proteins.* https://github.com/jolakopec/pdb-topology

## Acknowledgements

DSSP (Kabsch & Sander 1983; Hekkelman et al. 2025), Biopython, NumPy, Matplotlib, CATH, SCOPe. The designed-protein benchmark uses data made public by Adaptyv Bio and the participants of the GEM x Adaptyv RBX1 Binder Design Competition.

## Licence

MIT, see [LICENSE](LICENSE).
