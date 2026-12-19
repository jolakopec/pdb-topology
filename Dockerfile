FROM python:3.11-slim

# Install system dependencies including DSSP and uv
RUN apt-get update && apt-get install -y \
    curl \
    dssp \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN pip install uv

# Download DSSP compound data files
RUN mkdir -p /var/cache/libcifpp && \
    curl -s -o /var/cache/libcifpp/components.cif https://files.wwpdb.org/pub/pdb/data/monomers/components.cif && \
    curl -s -o /var/cache/libcifpp/mmcif_pdbx.dic https://mmcif.wwpdb.org/dictionaries/ascii/mmcif_pdbx_v50.dic

WORKDIR /work

# Copy project files
COPY pyproject.toml .
COPY pdb_topology/ ./pdb_topology/

# Install dependencies using uv (--system for Docker)
RUN uv pip install --system -e ".[dev,eval]"

# Set the entrypoint
ENTRYPOINT ["pdb-topology"]
