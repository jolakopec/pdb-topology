"""PDB file parsing and secondary structure analysis."""

import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path
from typing import NamedTuple

from Bio import PDB
from Bio.PDB import MMCIFParser, PDBIO, PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.PDBExceptions import PDBConstructionWarning

from .domain_models import ProteinDomain

# Optional _atom_site columns that Biopython's MMCIFParser requires but
# structure predictors (ESMFold, ColabFold) often omit. None of them carries
# structural meaning, so a constant default per atom is safe.
MMCIF_OPTIONAL_DEFAULTS = {
    "_atom_site.occupancy": "1.0",
    "_atom_site.B_iso_or_equiv": "0.0",
    "_atom_site.label_alt_id": ".",
    "_atom_site.pdbx_PDB_ins_code": "?",
}


def load_structure(path: str | Path, structure_id: str = "protein"):
    """Parse a PDB or mmCIF file (chosen by file extension) with Biopython."""
    path = Path(path)
    if path.suffix.lower() in (".cif", ".mmcif"):
        parser = MMCIFParser(QUIET=True)
        try:
            return parser.get_structure(structure_id, path)
        except KeyError as exc:
            if exc.args[0] not in MMCIF_OPTIONAL_DEFAULTS:
                raise
        return _load_mmcif_with_defaults(path, structure_id)
    parser = PDBParser(QUIET=True)
    return parser.get_structure(structure_id, path)


def _load_mmcif_with_defaults(path: Path, structure_id: str):
    """Parse an mmCIF file whose optional _atom_site columns are missing.

    MMCIF2Dict is public API, but MMCIFParser offers no public way to parse a
    patched dictionary, so the private ``_build_structure`` is used here. Only
    files that already failed the public path reach this function.
    """
    mmcif_dict = MMCIF2Dict(path)
    n_atoms = len(mmcif_dict["_atom_site.Cartn_x"])
    for key, default in MMCIF_OPTIONAL_DEFAULTS.items():
        if key not in mmcif_dict:
            mmcif_dict[key] = [default] * n_atoms
    parser = MMCIFParser(QUIET=True)
    parser._mmcif_dict = mmcif_dict
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=PDBConstructionWarning)
        parser._build_structure(structure_id)
        parser._structure_builder.set_header(parser._get_header())
    return parser._structure_builder.get_structure()


def write_dssp_input(model, path: str | Path):
    """Write a DSSP-safe PDB copy of ``model``; return (copied model, {new_id: original_id}).

    mkdssp >= 4 rejects blank chain IDs, so those are renamed to a free letter
    in the copy only. The original model is not modified.
    """
    model = model.copy()
    renamed = {}
    used = {chain.id for chain in model}
    for chain in list(model):
        if not chain.id.strip():
            new_id = next(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" if c not in used)
            used.add(new_id)
            renamed[new_id] = chain.id
            chain.id = new_id
    io = PDBIO()
    io.set_structure(model)
    io.save(str(path))
    return model, renamed


def find_dssp_executable():
    """Locate the DSSP binary, or raise with installation instructions."""
    import os

    for name in ("mkdssp", "dssp", "dssp-3"):
        exe = shutil.which(name)
        if exe:
            return exe
    for path in ("/usr/bin/dssp", "/usr/local/bin/dssp", "/app/.venv/bin/dssp"):
        if os.path.exists(path):
            return path
    raise RuntimeError(
        "DSSP executable not found. Please install DSSP:\n"
        "  Ubuntu/Debian: sudo apt install dssp\n"
        "  macOS: brew install dssp\n"
        "  Conda: conda install -c salilab dssp"
    )


def run_dssp_classic(model):
    """Run DSSP once in classic format; return (output lines, {new: original chain id}).

    Classic output carries both the secondary structure code and the beta-bridge
    partners, so one run serves both the assignment and the sheet model.
    """
    exe = find_dssp_executable()
    with tempfile.TemporaryDirectory() as tmp:
        pdb_path = Path(tmp) / "dssp_input.pdb"
        out_path = Path(tmp) / "out.dssp"
        _, renamed = write_dssp_input(model, pdb_path)
        result = subprocess.run([exe, "--output-format", "dssp", str(pdb_path), str(out_path)],
                                capture_output=True, text=True)
        if result.returncode != 0 or not out_path.exists():
            raise RuntimeError(f"DSSP failed to produce an output: {result.stderr.strip()[:200]}")
        return out_path.read_text().splitlines(), renamed


class SecondaryStructure(NamedTuple):
    """Secondary structure element."""
    ss_type: str  # 'H' for helix, 'E' for sheet, 'C' for coil
    start: int
    end: int
    chain: str


class ProteinStructure:
    """Container for parsed protein structure data."""

    def __init__(self, pdb_file: str | Path, detect_domains: bool = False):
        self.pdb_file = Path(pdb_file)
        self.structure = None
        self.sequence = {}
        self.secondary_structures = []
        self.domains = []
        self.uniprot_ids = {}
        self._load_structure()
        self._extract_sequence()
        self._assign_secondary_structure()

        if detect_domains:
            self._extract_uniprot_ids()
            self._detect_domains()

    def _load_structure(self) -> None:
        """Load PDB or mmCIF file using Biopython."""
        self.structure = load_structure(self.pdb_file, self.pdb_file.stem)

        has_backbone = any(
            all(atom in residue for atom in ("N", "CA", "C"))
            for residue in self.structure[0].get_residues()
        )
        if not has_backbone:
            raise ValueError(
                "No residues with full backbone atoms (N, CA, C) found. "
                "CA-only or coarse-grained models are not supported; "
                "secondary structure assignment needs the complete protein backbone."
            )

    def _extract_sequence(self) -> None:
        """Extract amino acid sequence from structure."""
        ppb = PDB.PPBuilder()
        for chain in self.structure.get_chains():
            chain_id = chain.id
            sequence = []
            for pp in ppb.build_peptides(chain):
                sequence.append(pp.get_sequence())
            if sequence:
                self.sequence[chain_id] = "".join(str(s) for s in sequence)

    def _assign_secondary_structure(self) -> None:
        """
        Assign secondary structure using a simple phi-psi angle heuristic.
        In production, this would use DSSP, but we use a simplified approach here.
        """
        dssp_available = False

        # Try to use DSSP if available
        try:
            from Bio.PDB import DSSP
            dssp_available = True
        except ImportError:
            pass

        if dssp_available and self.pdb_file.exists():
            self._assign_with_dssp()
        else:
            self._assign_with_heuristic()

    def dssp_classic(self):
        """Classic-format DSSP output for this structure, run once and cached."""
        if getattr(self, "_dssp_cache", None) is None:
            self._dssp_cache = run_dssp_classic(self.structure[0])
        return self._dssp_cache

    def dssp_secondary_structure(self) -> dict:
        """{(chain, resseq, icode): 'H'/'E'/'C'} from the cached DSSP run."""
        lines, renamed = self.dssp_classic()
        header = next(n for n, line in enumerate(lines) if line.startswith("  #  RESIDUE"))
        assignment = {}
        for line in lines[header + 1:]:
            if len(line) < 17 or line[13] == "!":  # chain break marker
                continue
            chain = renamed.get(line[11], line[11])
            code = line[16]
            simplified = "H" if code == "H" else ("E" if code == "E" else "C")
            assignment[(chain, int(line[5:10]), line[10])] = simplified
        return assignment

    def _assign_with_dssp(self) -> None:
        """Assign secondary structure from one DSSP run."""
        ss_by_chain = {}
        for (chain_id, resseq, _icode), ss_type in self.dssp_secondary_structure().items():
            ss_by_chain.setdefault(chain_id, []).append((resseq, ss_type))

        # Convert to continuous regions
        for chain_id in sorted(ss_by_chain.keys()):
            residues = sorted(ss_by_chain[chain_id])

            if not residues:
                continue

            current_ss = residues[0][1]
            start_res = residues[0][0]

            for i, (res_id, ss_type) in enumerate(residues[1:], 1):
                if ss_type != current_ss:
                    # End current region
                    self.secondary_structures.append(
                        SecondaryStructure(current_ss, start_res, residues[i - 1][0], chain_id)
                    )
                    current_ss = ss_type
                    start_res = res_id

            # Add final region
            self.secondary_structures.append(
                SecondaryStructure(current_ss, start_res, residues[-1][0], chain_id)
            )

    def _run_dssp(self, dssp_cls, dssp_exe):
        """Run DSSP on a normalised temporary PDB file written from the parsed model.

        This makes DSSP independent of the input format (PDB or mmCIF). Blank
        chain IDs are renamed to a free letter, because mkdssp >= 4 rejects
        them; ``self._dssp_chain_ids`` maps the renamed IDs back.
        """
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp_file = Path(tmp) / "dssp_input.pdb"
            model, self._dssp_chain_ids = write_dssp_input(self.structure[0], tmp_file)
            return dssp_cls(model, str(tmp_file), dssp=dssp_exe)

    def _assign_with_heuristic(self) -> None:
        """
        Assign secondary structure using simple phi-psi angle heuristic.
        This is a fallback when DSSP is not available.
        """
        ppb = PDB.PPBuilder()

        for chain in self.structure.get_chains():
            chain_id = chain.id

            for pp in ppb.build_peptides(chain):
                phi_psi = pp.get_phi_psi_list()

                current_ss = None
                ss_start = 0

                for i, (phi, psi) in enumerate(phi_psi):
                    if phi is None or psi is None:
                        ss = 'C'
                    else:
                        # Simple classification
                        # Helices: phi ~ -60°, psi ~ -45°
                        # Sheets: phi ~ -120°, psi ~ +120°
                        phi_deg = float(phi) * 180 / 3.14159
                        psi_deg = float(psi) * 180 / 3.14159

                        if -100 < phi_deg < -20 and -80 < psi_deg < -10:
                            ss = 'H'
                        elif -180 < phi_deg < -80 and 80 < psi_deg < 180:
                            ss = 'E'
                        else:
                            ss = 'C'

                    # Start or continue region
                    if current_ss is None:
                        current_ss = ss
                        ss_start = i + 1
                    elif current_ss != ss:
                        # Transition
                        self.secondary_structures.append(
                            SecondaryStructure(current_ss, ss_start, i, chain_id)
                        )
                        current_ss = ss
                        ss_start = i + 1

                # Add final region
                if current_ss is not None:
                    self.secondary_structures.append(
                        SecondaryStructure(current_ss, ss_start, len(phi_psi), chain_id)
                    )

    def get_chains(self) -> list[str]:
        """Get list of chain IDs."""
        return list(self.sequence.keys())

    def get_sequence(self, chain: str) -> str:
        """Get sequence for a specific chain."""
        return self.sequence.get(chain, "")

    def get_secondary_structures(self, chain: str) -> list[SecondaryStructure]:
        """Get secondary structures for a specific chain."""
        return [ss for ss in self.secondary_structures if ss.chain == chain]

    def _extract_uniprot_ids(self) -> None:
        """Extract UniProt IDs from DBREF records in PDB file.

        DBREF format: DBREF  pdbID chainID seqBegin seqEnd database accession
        Example: DBREF  1MBN A  1  153  UNP  P02185  MYG_PHYCA  1  153
        """
        try:
            with open(self.pdb_file, "r") as f:
                for line in f:
                    if line.startswith("DBREF"):
                        # Parse DBREF record
                        # Columns: 1-6: "DBREF ", 8: PDB ID, 10: Chain, 12-15: Seq Begin,
                        #          17-20: Seq End, 22-27: Database, 29-38: Accession
                        chain_id = line[12].strip()
                        database = line[26:32].strip()
                        accession = line[33:41].strip()

                        if database == "UNP" and chain_id and accession:
                            self.uniprot_ids[chain_id] = accession
        except Exception as e:
            warnings.warn(
                f"Failed to extract UniProt IDs from DBREF records: {e}",
                category=RuntimeWarning,
            )

    def _detect_domains(self) -> None:
        """Detect domains for chains with UniProt IDs."""
        from .domain_detector import OnlineDomainDetector

        detector = OnlineDomainDetector()

        for chain, uniprot_id in self.uniprot_ids.items():
            try:
                chain_domains = detector.detect_domains(uniprot_id, chain)
                self.domains.extend(chain_domains)
            except Exception as e:
                warnings.warn(
                    f"Domain detection failed for chain {chain} "
                    f"(UniProt ID {uniprot_id}): {e}",
                    category=RuntimeWarning,
                )

    def get_domains(self, chain: str) -> list[ProteinDomain]:
        """Get domains for a specific chain."""
        return [d for d in self.domains if d.chain == chain]
