"""pdb-topology: topology diagrams of protein structures from PDB or mmCIF files."""

from .domain_models import ProteinDomain
from .domain_detector import DomainDetector, OnlineDomainDetector

__version__ = "0.1.0"

__all__ = ["ProteinDomain", "DomainDetector", "OnlineDomainDetector"]
