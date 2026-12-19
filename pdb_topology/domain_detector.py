"""Protein domain detection using various backends."""

from abc import ABC, abstractmethod
import sys
import warnings
import requests
from typing import List

from .domain_models import ProteinDomain


class DomainDetector(ABC):
    """Abstract base class for domain detection strategies."""

    @abstractmethod
    def detect_domains(self, uniprot_id: str, chain: str) -> List[ProteinDomain]:
        """Detect domains for a given UniProt ID.

        Args:
            uniprot_id: UniProt ID (e.g., 'P02185')
            chain: Chain identifier (e.g., 'A')

        Returns:
            List of ProteinDomain objects
        """
        pass


class OnlineDomainDetector(DomainDetector):
    """Detect domains using UniProt REST API.

    Sends the UniProt accession found in the file's DBREF records to
    rest.uniprot.org. Only used when the user asks for --online-domains.
    """

    def __init__(self, timeout: int = 10):
        """Initialize detector.

        Args:
            timeout: HTTP request timeout in seconds
        """
        self.timeout = timeout
        self.base_url = "https://rest.uniprot.org/uniprotkb"

    def detect_domains(self, uniprot_id: str, chain: str) -> List[ProteinDomain]:
        """Detect domains using UniProt API.

        Args:
            uniprot_id: UniProt ID (e.g., 'P02185')
            chain: Chain identifier

        Returns:
            List of ProteinDomain objects, empty list on failure
        """
        try:
            # Query UniProt API -- announce exactly what leaves the machine first
            url = f"{self.base_url}/{uniprot_id}.json"
            sys.stderr.write(f"Network: sending UniProt accession {uniprot_id} to {url} "
                             f"(no coordinates or sequence are sent)\n")
            response = requests.get(url, timeout=self.timeout)
            response.raise_for_status()

            data = response.json()
            domains = self._extract_domains(data, chain)
            return domains

        except requests.exceptions.RequestException as e:
            warnings.warn(
                f"Domain detection failed for UniProt ID {uniprot_id}: {e}",
                category=RuntimeWarning,
            )
            return []
        except Exception as e:
            warnings.warn(
                f"Unexpected error during domain detection for {uniprot_id}: {e}",
                category=RuntimeWarning,
            )
            return []

    def _extract_domains(self, uniprot_data: dict, chain: str) -> List[ProteinDomain]:
        """Extract domain and region annotations from UniProt JSON response.

        Args:
            uniprot_data: UniProt API JSON response
            chain: Chain identifier

        Returns:
            List of ProteinDomain objects (includes both domains and regions)
        """
        domains = []

        # Navigate to features array
        features = uniprot_data.get("features", [])

        for feature in features:
            feature_type = feature.get("type", "")

            # Look for domain and region features
            if feature_type in ("Domain", "Region"):
                domain = self._parse_domain_feature(feature, chain, feature_type)
                if domain:
                    domains.append(domain)

        return domains

    def _parse_domain_feature(
        self, feature: dict, chain: str, feature_type: str = "Domain"
    ) -> ProteinDomain | None:
        """Parse a single domain or region feature from UniProt.

        Args:
            feature: Domain/region feature from UniProt API
            chain: Chain identifier
            feature_type: Feature type from UniProt ("Domain" or "Region")

        Returns:
            ProteinDomain object or None if parsing fails
        """
        try:
            # Extract required fields
            location = feature.get("location", {})
            start_obj = location.get("start", {})
            end_obj = location.get("end", {})

            start = start_obj.get("value")
            end = end_obj.get("value")

            if start is None or end is None:
                return None

            # Extract name and description
            description = feature.get("description", "")
            xrefs = feature.get("featureCrossReferences", [])

            # Try to get name from cross-references
            feature_name = None
            if xrefs:
                # First cross-reference usually has the name
                feature_name = xrefs[0].get("id", "")

            if not feature_name:
                feature_name = description or f"Unknown {feature_type}"

            # Extract database and accession
            database = "UniProt"
            accession = ""

            if xrefs:
                # Try to get more specific accession
                for ref in xrefs:
                    accession = ref.get("id", "")
                    if accession:
                        break

            # Create ProteinDomain object
            return ProteinDomain(
                name=feature_name,
                database=database,
                accession=accession,
                start=start,
                end=end,
                chain=chain,
                description=description,
                feature_type=feature_type,
            )

        except (KeyError, TypeError, ValueError):
            return None
