# Containers

## pdb-topology

**Image**: built from `Dockerfile` (`python:3.11-slim`), tagged `pdb-topology:latest`

**Purpose**: runs the tool and its tests. Contains Python, all dependencies, DSSP (`mkdssp`, from the Debian `dssp` package) and the wwPDB reference files DSSP needs (`components.cif`, `mmcif_pdbx.dic`, downloaded at build time into `/var/cache/libcifpp/`).

**Usage**:
```bash
docker compose build
docker compose run --rm pdb-topology /data/benchmark/1IGT.pdb -o /work/1igt.png   # a diagram
docker compose run --rm --entrypoint pytest pdb-topology tests/                    # the tests
```
`./test_data` is mounted at `/data` and the repository folder at `/work`.
