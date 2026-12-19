"""Generate markdown analysis reports for protein topology."""

from pathlib import Path
import numpy as np

from .parser import ProteinStructure


class ReportGenerator:
    """Generate markdown analysis reports for protein structures."""

    def __init__(self, protein: ProteinStructure, chain: str):
        """Initialize report generator.

        Args:
            protein: ProteinStructure instance
            chain: Chain ID to analyze
        """
        self.protein = protein
        self.chain = chain
        self.ss_list = protein.get_secondary_structures(chain)
        self.domains = protein.get_domains(chain)

    def generate(self, output_path: str, include_contacts: bool = False) -> None:
        """Generate markdown report and save to file.

        Args:
            output_path: Path to save markdown file
            include_contacts: Whether to include SS contact analysis
        """
        report = self._build_report(include_contacts)
        Path(output_path).write_text(report, encoding='utf-8')

    def _build_report(self, include_contacts: bool = False) -> str:
        """Build markdown report content.

        Args:
            include_contacts: Whether to include contact analysis

        Returns:
            Markdown report as string
        """
        sections = []

        # Title
        pdb_id = self.protein.structure.get_id() if hasattr(self.protein.structure, 'get_id') else 'Unknown'
        sections.append(f"# Protein Topology Analysis Report\n")
        sections.append(f"## {pdb_id} - Chain {self.chain}\n")

        # Protein summary
        sections.append(self._protein_summary())

        # Secondary structure composition
        sections.append(self._ss_composition())

        # Domain detection
        sections.append(self._domain_detection())

        # Inter-domain connections
        if len(self.domains) > 1:
            sections.append(self._inter_domain_connections())

        # Contact analysis
        if include_contacts:
            sections.append(self._contact_analysis())

        return '\n'.join(sections)

    def _protein_summary(self) -> str:
        """Generate protein summary section."""
        sequence = self.protein.get_sequence(self.chain)
        ss_count = len(self.ss_list)

        return f"""### Protein Summary
- **Chain:** {self.chain}
- **Length:** {len(sequence)} residues
- **Secondary Structures:** {ss_count} regions
"""

    def _ss_composition(self) -> str:
        """Generate secondary structure composition."""
        helix_count = sum(1 for ss in self.ss_list if ss.ss_type == 'H')
        strand_count = sum(1 for ss in self.ss_list if ss.ss_type == 'E')
        coil_count = sum(1 for ss in self.ss_list if ss.ss_type == 'C')

        helix_res = sum(ss.end - ss.start + 1 for ss in self.ss_list if ss.ss_type == 'H')
        strand_res = sum(ss.end - ss.start + 1 for ss in self.ss_list if ss.ss_type == 'E')
        coil_res = sum(ss.end - ss.start + 1 for ss in self.ss_list if ss.ss_type == 'C')

        return f"""### Secondary Structure Composition
| Type | Count | Residues |
|------|-------|----------|
| Helix (α) | {helix_count} | {helix_res} |
| Strand (β) | {strand_count} | {strand_res} |
| Coil | {coil_count} | {coil_res} |
"""

    def _domain_detection(self) -> str:
        """Generate domain detection section."""
        if not self.domains:
            return "### Domain Detection\nNo domains detected.\n"

        method = ", ".join(sorted({d.database for d in self.domains}))

        rows = []
        for i, domain in enumerate(self.domains):
            domain_type = "Discontinuous" if domain.is_discontinuous else "Contiguous"
            ss_in_domain = sum(1 for ss in self.ss_list if domain.contains_residue(ss.start))
            range_str = domain.format_ranges() if hasattr(domain, 'format_ranges') else f"{domain.start}-{domain.end}"
            rows.append(f"| {domain.name} | {range_str} | {domain_type} | {ss_in_domain} |")

        table = "| Domain | Ranges | Type | SS Elements |\n|--------|--------|------|-------------|\n" + '\n'.join(rows)

        return f"""### Domain Detection
**Method:** {method}

{table}
"""

    def _inter_domain_connections(self) -> str:
        """Generate inter-domain connections section."""
        if len(self.domains) <= 1:
            return ""

        connections = []
        seen_transitions = set()

        # Find domain transitions in sequence
        # Create sorted list of residue ranges with domain info
        transitions = []
        for domain in self.domains:
            for start, end in domain.ranges:
                transitions.append((start, end, domain.name))

        # Sort by start position
        transitions.sort(key=lambda x: x[0])

        # Find transitions between different domains
        for i in range(len(transitions) - 1):
            _, end1, domain1 = transitions[i]
            start2, _, domain2 = transitions[i + 1]

            if domain1 != domain2:
                transition_key = tuple(sorted([domain1, domain2]))
                if transition_key not in seen_transitions:
                    seen_transitions.add(transition_key)
                    connections.append((domain1, domain2, end1, start2))

        if not connections:
            return ""

        rows = []
        for from_d, to_d, from_res, to_res in connections:
            rows.append(f"- {from_d} ↔ {to_d}: between residues {from_res} and {to_res}")

        total_transitions = len(connections)
        return f"""### Inter-Domain Connections
Total inter-domain transitions: {total_transitions}

{chr(10).join(rows)}
"""

    def _contact_analysis(self) -> str:
        """Generate SS contact analysis section."""
        # Compute SS centers from PDB coordinates
        ss_centers = self._compute_ss_centers()

        if not ss_centers or len(ss_centers) < 2:
            return ""

        # Calculate pairwise distances
        contact_threshold = 10.0  # Angstroms
        contacts = []

        for i in range(len(self.ss_list)):
            if i not in ss_centers:
                continue
            for j in range(i + 1, len(self.ss_list)):
                if j not in ss_centers:
                    continue

                center_i = np.array(ss_centers[i])
                center_j = np.array(ss_centers[j])
                dist = np.linalg.norm(center_i - center_j)

                if dist < contact_threshold:
                    ss_i = self.ss_list[i]
                    ss_j = self.ss_list[j]
                    label_i = f"{ss_i.ss_type}{i+1}"
                    label_j = f"{ss_j.ss_type}{j+1}"
                    contacts.append((label_i, label_j, dist))

        if not contacts:
            return """### Secondary Structure Element Interactions
No contacts found within 10.0 Å threshold.
"""

        # Sort by distance
        contacts.sort(key=lambda x: x[2])

        # Top contacts
        top_n = min(10, len(contacts))
        rows = []
        for i, (l1, l2, dist) in enumerate(contacts[:top_n], 1):
            rows.append(f"{i}. {l1} ↔ {l2}: {dist:.1f} Å")

        return f"""### Secondary Structure Element Interactions
**Total SS-SS contacts (< 10.0 Å):** {len(contacts)}

**Top {top_n} closest contacts:**
{chr(10).join(rows)}
"""

    def _compute_ss_centers(self) -> dict:
        """Compute center of mass for each SS element from PDB coordinates.

        Returns:
            dict mapping SS index to (x, y, z) center coordinates
        """
        ss_centers = {}

        try:
            structure = self.protein.structure
            if not structure:
                return ss_centers

            # Get chain
            chain = structure[0][self.chain]

            for idx, ss in enumerate(self.ss_list):
                # Collect all CA atoms in this SS element
                coords = []
                for res_id in range(ss.start, ss.end + 1):
                    try:
                        residue = chain[res_id]
                        if 'CA' in residue:
                            ca = residue['CA']
                            coords.append(ca.get_coord())
                    except (KeyError, AttributeError):
                        continue

                if coords:
                    # Calculate center of mass
                    center = np.mean(coords, axis=0)
                    ss_centers[idx] = tuple(center)

        except (AttributeError, KeyError, TypeError):
            # Return empty dict if structure access fails
            pass

        return ss_centers
