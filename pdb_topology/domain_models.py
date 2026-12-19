"""Protein domain data models."""

from typing import List, Tuple
from pydantic import BaseModel, Field, model_validator


class ProteinDomain(BaseModel):
    """Represents a protein domain or region annotation.

    Supports both contiguous and discontinuous domains. A discontinuous domain
    has multiple non-adjacent sequence ranges (e.g., domain A split by inserted domain B).

    Example discontinuous domain (pyruvate kinase domain A):
        ranges=[(1, 116), (219, 400)]  # Domain B inserted at 117-218
    """

    name: str = Field(..., description="Domain/region name, e.g., 'CBS domain 1'")
    database: str = Field(..., description="Database source, e.g., 'Pfam', 'UniProt'")
    accession: str = Field(..., description="Database accession, e.g., 'PF00571'")
    ranges: List[Tuple[int, int]] = Field(
        ...,
        description="List of (start, end) residue ranges. Single range for contiguous domains."
    )
    chain: str = Field(..., description="Chain identifier")
    description: str = Field(default="", description="Optional detailed description")
    feature_type: str = Field(default="Domain", description="Feature type: 'Domain', 'Region', etc.")

    class Config:
        frozen = True  # Make immutable

    @model_validator(mode='before')
    @classmethod
    def convert_start_end_to_ranges(cls, data):
        """Convert legacy start/end format to ranges format."""
        if isinstance(data, dict):
            # If ranges not provided but start/end are, convert them
            if 'ranges' not in data and 'start' in data and 'end' in data:
                data['ranges'] = [(data['start'], data['end'])]
                # Remove start/end to avoid validation errors
                data.pop('start', None)
                data.pop('end', None)
        return data

    @property
    def start(self) -> int:
        """First residue of the domain (minimum across all ranges)."""
        return min(r[0] for r in self.ranges)

    @property
    def end(self) -> int:
        """Last residue of the domain (maximum across all ranges)."""
        return max(r[1] for r in self.ranges)

    @property
    def is_discontinuous(self) -> bool:
        """True if domain has multiple non-adjacent ranges."""
        return len(self.ranges) > 1

    @property
    def total_residues(self) -> int:
        """Total number of residues across all ranges."""
        return sum(end - start + 1 for start, end in self.ranges)

    def contains_residue(self, residue: int) -> bool:
        """Check if a residue number falls within any of the domain's ranges."""
        return any(start <= residue <= end for start, end in self.ranges)

    def get_sorted_ranges(self) -> List[Tuple[int, int]]:
        """Return ranges sorted by start position."""
        return sorted(self.ranges, key=lambda r: r[0])

    def format_ranges(self) -> str:
        """Format ranges as human-readable string."""
        sorted_ranges = self.get_sorted_ranges()
        return ", ".join(f"{s}-{e}" for s, e in sorted_ranges)
