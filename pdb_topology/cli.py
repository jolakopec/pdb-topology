"""Command-line interface for PDB topology visualization."""

import argparse
import re
import sys
from pathlib import Path
from typing import List

from . import __version__
from .parser import ProteinStructure
from .visualizer import TopologyVisualizer
from .domain_models import ProteinDomain
from .report_generator import ReportGenerator
from .colored_output import Colors


def parse_manual_domains(domain_string: str, chain: str) -> List[ProteinDomain]:
    """Parse user-specified domain boundaries.

    Supported formats:
    - Simple ranges: "1-100,101-200,201-300"
    - Named domains: "Catalytic:1-100,Regulatory:101-200"
    - Mixed: "1-100,CBS:101-200,201-300"
    - Discontinuous domains (repeated names): "A:1-116,B:117-218,A:219-400"
      This creates domain A with ranges [(1,116), (219,400)] and domain B with [(117,218)]

    Args:
        domain_string: Comma-separated domain specifications
        chain: Chain identifier

    Returns:
        List of ProteinDomain objects (merged by name for discontinuous domains)

    Raises:
        ValueError: If format is invalid
    """
    from collections import OrderedDict

    # First pass: collect all ranges grouped by name
    domain_ranges: OrderedDict[str, List[tuple]] = OrderedDict()
    parts = domain_string.split(',')
    unnamed_counter = 0

    for part in parts:
        part = part.strip()
        if not part:
            continue

        # Check if it has a name (Name:start-end)
        if ':' in part:
            name_part, range_part = part.split(':', 1)
            name = name_part.strip()
        else:
            range_part = part
            unnamed_counter += 1
            name = f"Domain {unnamed_counter}"

        # Parse the range (start-end)
        range_match = re.match(r'^(-?\d+)\s*-\s*(-?\d+)$', range_part.strip())
        if not range_match:
            raise ValueError(
                f"Invalid domain range '{range_part}'. "
                f"Expected format: start-end (e.g., '1-100')"
            )

        start = int(range_match.group(1))
        end = int(range_match.group(2))

        if start > end:
            raise ValueError(
                f"Invalid domain range '{range_part}': start ({start}) must not be greater than end ({end})"
            )

        # Add range to the domain (create new list if first occurrence)
        if name not in domain_ranges:
            domain_ranges[name] = []
        domain_ranges[name].append((start, end))

    # Second pass: create ProteinDomain objects with merged ranges
    domains = []
    for i, (name, ranges) in enumerate(domain_ranges.items()):
        # Sort ranges by start position
        sorted_ranges = sorted(ranges, key=lambda r: r[0])

        # Format description based on whether discontinuous
        if len(sorted_ranges) == 1:
            desc = f"User-defined domain (residues {sorted_ranges[0][0]}-{sorted_ranges[0][1]})"
        else:
            range_strs = [f"{s}-{e}" for s, e in sorted_ranges]
            desc = f"User-defined discontinuous domain (residues {', '.join(range_strs)})"

        domain = ProteinDomain(
            name=name,
            database="Manual",
            accession=f"MANUAL_{i + 1}",
            ranges=sorted_ranges,
            chain=chain,
            description=desc,
            feature_type="ManualDomain",
        )
        domains.append(domain)

    return domains


def domain_threshold(value):
    """argparse type for --domain-threshold: a conductance in (0, 1]."""
    try:
        threshold = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}")
    if not 0 < threshold <= 1:
        raise argparse.ArgumentTypeError(f"must be above 0 and at most 1, got {value}")
    return threshold


def report_conductance_domains(protein, chain, n_domains=None, threshold=None):
    """Set protein.domains from conductance splitting and explain the evidence.

    Uncertain splits still give domains (so a diagram is drawn), but the user is
    told and given a --manual-domains string to correct.
    """
    from .conductance_domains import find_domains, measured_rate, CERTAIN_BELOW, DEFAULT_THRESHOLD

    if threshold is None:
        threshold = DEFAULT_THRESHOLD
    result = find_domains(protein.structure, chain, protein.get_secondary_structures(chain),
                          threshold=threshold, n_domains=n_domains)
    names = [chr(65 + k) for k in range(len(result['domains']))]
    protein.domains = [
        ProteinDomain(name=name, database='Conductance', accession=f'COND_{name}',
                      ranges=d['ranges'], chain=chain, feature_type='StructuralDomain')
        for name, d in zip(names, result['domains'])
    ]

    def evidence(phi):
        rate = measured_rate(phi)
        seen = (f"splits like this matched a CATH boundary {rate[0]:.0%} of the time (n={rate[1]})"
                if rate else 'not covered by the CATH benchmark')
        return f"conductance {phi:.3f}: {seen}"

    rule = f"forced to {n_domains}" if n_domains else f"threshold {threshold:g}"
    print(f"Domains: {len(protein.domains)} (conductance, {rule}; cuts only between helices/strands)")
    for name, d in zip(names, result['domains']):
        ranges = ', '.join(f"{a}-{b}" for a, b in d['ranges'])
        note = f"  [split off at {evidence(d['conductance'])}]" if d['conductance'] is not None else ''
        print(f"  - {name}: {ranges}{note}")
    if result['near_miss'] is not None and not n_domains:
        print(f"  Best split not made: {evidence(result['near_miss'])}")

    if result['uncertain']:
        manual = ','.join(f"{name}:{a}-{b}" for name, d in zip(names, result['domains'])
                          for a, b in d['ranges'])
        sys.stderr.write(
            f"\n{Colors.YELLOW}! Domain boundaries are uncertain: "
            f"{'; '.join(result['uncertain'])} (splits are reliable below {CERTAIN_BELOW}).\n"
            f"  The diagram is drawn with these boundaries anyway. Please check them and, if "
            f"needed, rerun with corrected ones, e.g.\n"
            f"  --manual-domains \"{manual}\"{Colors.RESET}\n\n")


def main() -> int:
    """Main CLI entry point."""
    # `pdb-topology compare ...` routes to the comparison tool; everything else
    # keeps the original single-structure interface.
    if len(sys.argv) > 1 and sys.argv[1] == 'compare':
        from .compare_cli import main as compare_main
        return compare_main(sys.argv[2:])

    parser = argparse.ArgumentParser(
        description='Generate PNG topology diagrams from PDB protein structure files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage (first chain, secondary structure only)
  pdb-topology input.pdb -o output.png

  # Specific chain visualization
  pdb-topology input.pdb -o output.png -c A

  # With automatic domain split (offline)
  pdb-topology input.pdb -o output.png --domains

  # With UniProt domain detection (online)
  pdb-topology input.pdb -o output.png --domains

  # Manual domain boundaries (simple ranges)
  pdb-topology input.pdb -o output.png --manual-domains "1-100,101-200,201-300"

  # Manual domain boundaries (named domains)
  pdb-topology input.pdb -o output.png --manual-domains "Catalytic:1-394,CBS:395-551"

  # Discontinuous domains (repeated names merge into one domain)
  # Example: Domain A split by inserted Domain B (like pyruvate kinase)
  pdb-topology input.pdb -o output.png --manual-domains "A:1-116,B:117-218,A:219-400,C:401-530"

  # High quality output
  pdb-topology input.pdb -o output.png --dpi 300

  # Generate analysis report
  pdb-topology input.pdb -o output.png --domains --report

  # Generate report with detailed contact analysis
  pdb-topology input.pdb -o output.png --domains --report --contact-analysis

  # Automatic domain split (offline)
  pdb-topology input.pdb -o output.png --domains

  # Force a domain count
  pdb-topology input.pdb -o output.png --domains --num-domains 2

  # Fewer, more certain domain splits (expert setting, default 0.08)
  pdb-topology input.pdb -o output.png --domains --domain-threshold 0.06
        """,
    )

    parser.add_argument(
        'pdb_file',
        type=str,
        help='PDB file to process',
    )

    parser.add_argument(
        '-o', '--output',
        type=str,
        required=True,
        help='Output PNG file path',
    )

    parser.add_argument(
        '-c', '--chain',
        type=str,
        default=None,
        help='Chain ID to visualize (default: first chain)',
    )

    parser.add_argument(
        '--dpi',
        type=int,
        default=150,
        help='DPI for PNG output (default: 150)',
    )

    domain_source = parser.add_mutually_exclusive_group()
    domain_source.add_argument(
        '--domains',
        action='store_true',
        help='Detect and visualize protein domains offline, from 3D contacts (nothing is sent over the network)',
    )

    domain_source.add_argument(
        '--online-domains',
        action='store_true',
        help=('Fetch domain annotations from UniProt instead. SENDS the UniProt accession(s) '
              'found in the file\'s DBREF records to rest.uniprot.org'),
    )

    parser.add_argument(
        '--manual-domains',
        type=str,
        metavar='RANGES',
        help=(
            'Manually specify domain boundaries. '
            'Format: "Name:start-end,..." with repeated names for discontinuous domains. '
            'Examples: "1-100,101-200" or "Catalytic:1-394,CBS:395-551" or '
            '"A:1-116,B:117-218,A:219-400" (domain A with inserted domain B)'
        ),
    )

    parser.add_argument(
        '--report',
        action='store_true',
        help='Generate markdown analysis report alongside PNG (same basename with .md extension)',
    )

    parser.add_argument(
        '--contact-analysis',
        action='store_true',
        help='Include detailed SS-SS contact analysis in report (slower for large proteins)',
    )

    parser.add_argument(
        '--show-contacts',
        action='store_true',
        help='Overlay contact edges on topology diagram showing SSE-SSE interactions',
    )

    parser.add_argument(
        '--contact-matrix',
        action='store_true',
        help='Generate NxN contact strength heatmap as separate output file',
    )

    parser.add_argument(
        '--num-domains',
        type=int,
        metavar='N',
        help='Force --domains to use N domains (the N weakest cuts; the threshold is ignored)',
    )

    parser.add_argument(
        '--domain-threshold',
        type=domain_threshold,
        default=None,
        metavar='T',
        help=('For experts, with --domains (default: 0.08). A part of the chain is '
              'split off as a domain when its conductance - contacts to the rest of the chain '
              'divided by the contacts of the smaller side - is below T. Lower T = fewer, more '
              'certain splits; higher T = more splits. Measured on CATH chains: splits below '
              '0.04 matched a CATH boundary 71-75%% of the time, 0.06-0.08 only 37%%. '
              'On held-out CATH chains 0.08 gives the best domain count (71%%); 0.06 keeps more '
              'single-domain chains whole (24/25 vs 20/25) but misses weak real splits '
              '(boundary recall 57%% vs 80%%). Ignored with --num-domains.'),
    )

    parser.add_argument(
        '--spacing',
        type=float,
        default=None,
        metavar='N',
        help='Distance between SS elements in coord units (default: 2.5)',
    )

    parser.add_argument(
        '--style',
        choices=['modern', 'classic', 'pencil'],
        default='modern',
        help='Visual style for the diagram (default: modern)',
    )

    parser.add_argument(
        '-v', '--version',
        action='version',
        version=f'%(prog)s {__version__}',
    )

    args = parser.parse_args()

    # Validate argument combinations
    if args.manual_domains and args.domains:
        print(
            "Warning: --manual-domains overrides --domains. "
            "Using manual domain boundaries.",
            file=sys.stderr
        )

    try:
        pdb_file = Path(args.pdb_file)

        if not pdb_file.exists():
            print(f"Error: PDB file not found: {pdb_file}", file=sys.stderr)
            return 1

        print(f"Loading PDB file: {pdb_file}")

        # Domains from UniProt are fetched while loading; --domains and
        # --manual-domains are applied after loading.
        protein = ProteinStructure(
            pdb_file,
            detect_domains=args.online_domains and not args.manual_domains,
        )

        chains = protein.get_chains()
        print(f"Found chains: {', '.join(chains)}")

        chain = args.chain or chains[0]
        sequence = protein.get_sequence(chain)
        ss_list = protein.get_secondary_structures(chain)

        print(f"Chain {chain}: {len(sequence)} residues")
        print(f"Secondary structures: {len(ss_list)} regions")

        # Determine if we should show domains
        show_domains = False

        # Handle manual domains
        if args.manual_domains:
            try:
                manual_domains = parse_manual_domains(args.manual_domains, chain)
                # Replace any detected domains with manual ones
                protein.domains = manual_domains
                show_domains = True
                print(f"Manual domains: {len(manual_domains)}")
                for domain in manual_domains:
                    if domain.is_discontinuous:
                        print(f"  - {domain.name} ({domain.format_ranges()}) [discontinuous]")
                    else:
                        print(f"  - {domain.name} ({domain.start}-{domain.end})")
            except ValueError as e:
                print(f"Error parsing manual domains: {e}", file=sys.stderr)
                return 1

        elif args.domains:
            report_conductance_domains(protein, chain, args.num_domains, args.domain_threshold)
            show_domains = True

        elif args.online_domains:
            chain_domains = protein.get_domains(chain)
            if chain_domains:
                print(f"Domains found: {len(chain_domains)} (UniProt)")
                for domain in chain_domains:
                    if domain.is_discontinuous:
                        print(f"  - {domain.name} ({domain.format_ranges()}) [{domain.feature_type}] [discontinuous]")
                    else:
                        print(f"  - {domain.name} ({domain.start}-{domain.end}) [{domain.feature_type}]")
                show_domains = True
            else:
                print("No domains found for this chain")

        print(f"Generating topology diagram...")

        visualizer = TopologyVisualizer(protein, style=args.style)
        if args.spacing is not None:
            visualizer.ELEMENT_SPACING = args.spacing

        visualizer.create_diagram(
            args.output, chain=chain, dpi=args.dpi, show_domains=show_domains,
            show_contacts=args.show_contacts, show_contact_matrix=args.contact_matrix
        )

        print(f"✓ Topology diagram saved to: {args.output}")

        # Print additional output files if generated
        if args.contact_matrix:
            matrix_output = visualizer._get_matrix_output_path(args.output)
            print(f"✓ Contact matrix heatmap saved to: {matrix_output}")

        # Generate report if requested
        if args.report:
            report_path = str(Path(args.output).with_suffix('.md'))
            print(f"Generating analysis report...")
            reporter = ReportGenerator(protein, chain)
            reporter.generate(report_path, include_contacts=args.contact_analysis)
            print(f"✓ Analysis report saved to: {report_path}")

        return 0

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
