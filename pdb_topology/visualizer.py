"""Topology visualization - create PNG diagrams from protein structures."""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import patheffects
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon
from matplotlib.path import Path as MPath
from matplotlib.text import Annotation
import numpy as np
from Bio.PDB import NeighborSearch
from collections import defaultdict

from .parser import ProteinStructure, SecondaryStructure, load_structure
from .pencil_elements import draw_pencil_cylinder, draw_pencil_arrow, draw_pencil_loop, INK


class _TurnedAxes:
    """Stand-in for an Axes that turns everything drawn through it 90 degrees
    clockwise about (cx, cy): draws a pencil cylinder lying flat."""

    def __init__(self, ax, cx, cy):
        self._ax, self._cx, self._cy = ax, cx, cy

    def _turn(self, xs, ys):
        dx, dy = np.asarray(xs, float) - self._cx, np.asarray(ys, float) - self._cy
        return self._cx + dy, self._cy - dx

    def plot(self, xs, ys, *args, **kwargs):
        return self._ax.plot(*self._turn(xs, ys), *args, **kwargs)

    def add_line(self, line):
        line.set_data(*self._turn(*line.get_data()))
        return self._ax.add_line(line)

    def add_patch(self, patch):
        if isinstance(patch, mpatches.Ellipse):
            cx, cy = self._turn(*patch.get_center())
            patch.set_center((float(cx), float(cy)))
            patch.set_angle(patch.get_angle() - 90)
        else:
            patch.set_xy(np.column_stack(self._turn(*np.asarray(patch.get_xy()).T)))
        return self._ax.add_patch(patch)

    def __getattr__(self, name):
        return getattr(self._ax, name)


class TopologyVisualizer:
    """Create topology diagrams showing 3D spatial relationships of secondary structures."""

    # Scientific paper style - professional, publication-ready colors
    # Default colors (when domains are not shown)
    COLORS = {
        'H': '#A8D5E2',  # Light blue for helices
        'E': '#E8B4B4',  # Light red for sheets
    }

    EDGE_COLORS = {
        'H': '#3B7FA3',  # Dark blue
        'E': '#B85555',  # Dark red
    }

    LOOP_COLOR = '#5DADE2'  # Blue for loops

    ELEMENT_SPACING = 2.5  # coord units between SS element centres
    HIGHLIGHT_COLOR = '#B3412C'       # outline of elements differing in a comparison
    HIGHLIGHT_HATCH_COLOR = '#C9765F'  # their shading: a lighter tint of the same red
    PENCIL_OUTLINE_SCALE = 0.6  # pencil outline width relative to template elements

    # Domain-specific color pairs: (helix_color, strand_color)
    # Cycles through these if more than 5 domains
    DOMAIN_COLOR_PAIRS = [
        ('#A8D5E2', '#E8B4B4'),  # Domain 0: Light blue (H) + Light red (E)
        ('#3B7FA3', '#B85555'),  # Domain 1: Dark blue (H) + Dark red (E)
        ('#C8E6C9', '#558B2F'),  # Domain 2: Light green (H) + Dark olive (E)
        ('#E1BEE7', '#7B1FA2'),  # Domain 3: Light purple (H) + Dark purple (E)
        ('#B2DFDB', '#00796B'),  # Domain 4: Light teal (H) + Dark teal (E)
    ]

    # Pencil style with domains: one hue per domain, (helix, strand) = (lighter, darker)
    PENCIL_DOMAIN_COLOURS = [
        ('#5B8FC9', '#1F4E8C'),  # blue
        ('#5FAF6A', '#2E6B34'),  # green
        ('#A17FC8', '#5B3A8C'),  # violet
        ('#E0904A', '#9A4E16'),  # orange
        ('#4FB0B0', '#1F6B6B'),  # teal
    ]

    def __init__(self, protein: ProteinStructure, style: str = 'modern'):
        self.protein = protein
        self.style = style
        self.fig = None
        self.ax = None
        self.elements = {}
        self.structure = None
        self.contact_map = None
        self.ss_contacts = None
        self.domain_colors = {}  # Maps domain name to color

    @property
    def _style_loop_color(self) -> str:
        return {'modern': '#2A7A88', 'classic': '#6BAED6', 'pencil': '#444444'}.get(
            self.style, self.LOOP_COLOR
        )

    def create_diagram(
        self, output_file: str | Path, chain: str = None, dpi: int = 150, show_domains: bool = False,
        show_contacts: bool = False, show_contact_matrix: bool = False, style: str = None
    ) -> None:
        """Create and save topology diagram.

        Args:
            output_file: Output file path
            chain: Chain ID to visualize (default: first chain)
            dpi: DPI for PNG output
            show_domains: Whether to color-code by domains
            show_contacts: Whether to overlay contact edges on topology diagram
            show_contact_matrix: Whether to generate contact strength heatmap
        """
        if style is not None:
            self.style = style

        if chain is None:
            chains = self.protein.get_chains()
            if not chains:
                raise ValueError("No chains found in structure")
            chain = chains[0]

        ss_list = self.protein.get_secondary_structures(chain)
        # Filter to only helices and sheets (exclude coils)
        ss_list = [ss for ss in ss_list if ss.ss_type in ('H', 'E')]

        if not ss_list:
            raise ValueError(f"No secondary structures found for chain {chain}")

        self._load_structure(self.protein.pdb_file)

        # Analyze 3D contacts between secondary structures
        self._compute_ss_contacts(ss_list, chain)

        # Get domains for this chain
        domains = self.protein.get_domains(chain)

        # Compute domain grouping if showing domains
        self.domain_grouping = None
        self.ss_to_domain = None
        if show_domains and domains:
            self.ss_to_domain = self._map_ss_to_domains(ss_list, chain, domains)
            self.domain_grouping = self._group_ss_by_domain(ss_list, self.ss_to_domain, domains)

        # Layout based on 3D contacts and topology (determines positions)
        self._layout_topology(ss_list, chain)

        # Prepare domain colors if showing domains
        if show_domains:
            self._prepare_domain_colors(chain)

        # Calculate appropriate figure size based on topology extent
        fig_width, fig_height = self._calculate_figure_size()

        # Create figure with calculated size
        self.fig, self.ax = plt.subplots(figsize=(fig_width, fig_height), dpi=100)

        from .pencil_elements import PAPER as _PENCIL_PAPER
        if self.style == 'pencil':
            self._pencil_num_texts, self._pencil_name_texts = [], []
            self.ax.set_facecolor(_PENCIL_PAPER)
            self.fig.patch.set_facecolor(_PENCIL_PAPER)

        # Draw loops first (behind elements)
        self._draw_loops(ss_list)

        # Draw secondary structure elements
        self._draw_elements(ss_list)

        # Add N and C terminus labels
        self._draw_termini(ss_list)

        # Draw contact edges overlay if requested
        if show_contacts and self.ss_contacts:
            self._draw_contact_edges(ss_list, chain)

        # Draw domain boundaries if showing domains
        if show_domains and domains:
            self._draw_domain_boundaries(chain, domains)

        # Add domain legend if showing domains
        if show_domains:
            self._draw_domain_legend(chain)

        self._format_plot(chain)
        if self.style == 'pencil':
            self._fit_pencil_font_sizes()

        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        facecolor = _PENCIL_PAPER if self.style == 'pencil' else self.fig.get_facecolor()
        self.fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor=facecolor)
        plt.close(self.fig)

        # Generate contact matrix heatmap if requested
        if show_contact_matrix and self.ss_contacts:
            matrix_output = self._get_matrix_output_path(output_file)
            self._draw_contact_matrix(ss_list, chain, matrix_output, dpi)

    # Pencil body widths as a fraction of elem['width'] (helix, strand)
    _PENCIL_WIDTH_FACTOR = {'H': 0.7, 'E': 0.8}
    _PENCIL_NUM_FONT = dict(fontstyle='italic', fontfamily='serif')
    _PENCIL_NAME_FONT = dict(fontweight='bold')

    def _fit_pencil_font_sizes(self) -> None:
        """One font size per diagram for residue numbers and element names.

        Text is sized in points but elements in data units, so when the figure
        hits its width cap (or numbers reach 4 digits) fixed sizes collide.
        Shrink both sizes just enough that the widest label fits its space.
        Runs after _format_plot so the real points-per-unit can be measured.
        """
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextPath

        def width_at_1pt(text, font):
            prop = FontProperties(family=font.get('fontfamily'),
                                  style=font.get('fontstyle', 'normal'),
                                  weight=font.get('fontweight', 'normal'))
            return TextPath((0, 0), text, size=1, prop=prop).get_extents().width

        # flat helices lie beyond the row's element ends, clear of the numbers there
        elems = sorted((e for e in self.elements.values() if not e.get('flat')), key=lambda e: e['x'])
        self.ax.apply_aspect()
        (x0, _), (x1, _) = self.ax.transData.transform([(0, 0), (1, 0)])
        pt_per_unit = (x1 - x0) * 72 / self.fig.dpi
        body_w = [e['width'] * self._PENCIL_WIDTH_FACTOR.get(e['ss'].ss_type, 0.8)
                  for e in elems]

        # Residue numbers sit right of an element, so they must fit the gap
        # to the nearest element on its right *in the same row* (vertical
        # extents overlap; domain layouts stack rows that share x columns)
        def same_row(a, b):
            return abs(a['y'] - b['y']) < (a['height'] + b['height']) / 2

        gaps = []
        for i, (a, wa) in enumerate(zip(elems, body_w)):
            right = [(b, wb) for b, wb in zip(elems[i + 1:], body_w[i + 1:])
                     if b['x'] > a['x'] and same_row(a, b)]
            if right:
                b, wb = min(right, key=lambda bw: bw[0]['x'])
                gaps.append(b['x'] - a['x'] - wa / 2 - wb / 2 - 0.08 - 0.06)
        num_fs = 7.0
        if gaps:
            longest = max((str(n) for e in elems for n in (e['ss'].start, e['ss'].end)), key=len)
            num_fs = min(num_fs, min(gaps) * pt_per_unit / width_at_1pt(longest, self._PENCIL_NUM_FONT))

        # Element names sit inside the body
        name_fs = min([9.0] + [0.9 * w * pt_per_unit / width_at_1pt(e['label'], self._PENCIL_NAME_FONT)
                               for e, w in zip(elems, body_w)])
        for t in self._pencil_num_texts:
            t.set_fontsize(num_fs)
        for t in self._pencil_name_texts:
            t.set_fontsize(name_fs)

    def _load_structure(self, pdb_file) -> None:
        """Load the 3D structure."""
        self.structure = load_structure(pdb_file)

    def _compute_ss_contacts(self, ss_list: list[SecondaryStructure], chain_id: str) -> None:
        """Compute contacts between secondary structure elements based on 3D coordinates."""
        # Get all CA atoms for the chain
        chain = self.structure[0][chain_id]
        ca_atoms = []
        ca_to_res = {}

        for residue in chain:
            if residue.id[0] == ' ':  # Standard residue
                if 'CA' in residue:
                    ca = residue['CA']
                    ca_atoms.append(ca)
                    ca_to_res[ca] = residue.id[1]

        if not ca_atoms:
            self.ss_contacts = defaultdict(list)
            return

        # Build neighbor search
        ns = NeighborSearch(ca_atoms)

        # Map residues to SS elements
        res_to_ss = {}
        for i, ss in enumerate(ss_list):
            for res_num in range(ss.start, ss.end + 1):
                res_to_ss[res_num] = i

        # Find contacts between SS elements (CA-CA distance < 10Å)
        self.ss_contacts = defaultdict(set)
        contact_threshold = 10.0

        for atom in ca_atoms:
            res_num = ca_to_res[atom]
            if res_num not in res_to_ss:
                continue

            neighbors = ns.search(atom.coord, contact_threshold)
            for neighbor in neighbors:
                neighbor_res = ca_to_res.get(neighbor)
                if neighbor_res is None or neighbor_res not in res_to_ss:
                    continue

                ss_i = res_to_ss[res_num]
                ss_j = res_to_ss[neighbor_res]

                # Skip self-contacts only (allow sequential neighbors - they can be spatially close)
                if ss_i != ss_j:
                    self.ss_contacts[ss_i].add(ss_j)
                    self.ss_contacts[ss_j].add(ss_i)

    # Extra room between layout groups (domains) sharing a row: box margins plus a clear gap
    DOMAIN_GAP = 3.0
    # Extra room between the strand blocks of different sheets, as a fraction of ELEMENT_SPACING
    SHEET_GAP = 0.4
    # Vertical room between the domain boxes of two rows (box label + link lanes)
    ROW_GAP = 4.0
    # A helix lying flat: length along x, thickness, and gap to the ends of its neighbours
    FLAT_LENGTH = 2.0
    FLAT_THICKNESS = 1.4  # the upright helix width (width 2.0 * 0.7)
    FLAT_CLEARANCE = 0.5

    def _layout_topology(self, ss_list: list[SecondaryStructure], chain_id: str) -> None:
        """Place the elements in rows: one row per domain, further domains stacked above.

        * strands of a sheet are drawn left-to-right in sheet order (DSSP sheet
          model, pdb_topology/sheets.py) and point the same way exactly when
          they are parallel
        * helices and unpaired strands go next to the strand they connect to in
          sequence
        * the domain holding the N-terminus is the bottom row; every further
          domain (by first residue) is drawn in a row above the domain it is
          linked from, shifted so its first element sits directly above the
          element preceding it in sequence (higher up if that row is taken)
        * orientations are chosen so links in a row join element ends on the
          same side; where sheet directions forbid that, the fewest helices
          lie flat beyond the ends of their neighbours (_assign_orientations)
        * a domain row may be drawn mirrored left-to-right, so the links
          between domains cross as little as possible (_choose_mirrors); the
          N-terminal row never is
        """
        n = len(ss_list)
        if n == 0:
            return

        sheets, direction = self._sheet_model(ss_list, chain_id)
        groups = self._layout_groups(n)
        self._group_of = {i: g for g, members in enumerate(groups) for i in members}

        # Each group's own left-to-right x positions, starting at 0
        local_x = {}
        for group in groups:
            order, sheet_starts = self._order_group(group, sheets)
            x = 0.0
            for k, i in enumerate(order):
                if k > 0 and i in sheet_starts:
                    x += self.SHEET_GAP * self.ELEMENT_SPACING
                local_x[i] = x
                x += self.ELEMENT_SPACING

        helices = {i for i, ss in enumerate(ss_list) if ss.ss_type == 'H'}
        mirror = self._choose_mirrors(ss_list, groups, local_x, sheets, direction, helices)
        self._place_groups(ss_list, groups, local_x, mirror, sheets, direction, helices)

    def _place_groups(self, ss_list, groups, local_x, mirror, sheets, direction, helices) -> bool:
        """Lay out the groups (``mirror``: per group, drawn mirrored) into
        self.elements and the row geometry; False if a sheet split between
        groups could not be kept in sheet order."""
        n = len(ss_list)
        local_x = dict(local_x)
        for group, flip in zip(groups, mirror):
            if flip:
                right = max(local_x[i] for i in group)
                local_x.update({i: right - local_x[i] for i in group})

        # Rows and horizontal shifts, group by group in order of first element
        margin = (self.ELEMENT_SPACING + self.DOMAIN_GAP) / 2
        x_of, self._row_of = {}, {}
        spans = []  # (row, lo, hi) of placed groups
        in_order = True
        for group in groups:
            entry = min(group)
            if entry == 0 or entry - 1 not in x_of:
                shift, row = 0.0, 0
            else:
                shift = x_of[entry - 1] - local_x[entry]
                kept = self._keep_sheet_order(shift, group, local_x, x_of, sheets)
                in_order = in_order and kept is not None
                shift = shift if kept is None else kept
                row = self._row_of[entry - 1] + 1
            lo = min(local_x[i] for i in group) + shift - margin
            hi = max(local_x[i] for i in group) + shift + margin
            while any(r == row and lo < h and l < hi for r, l, h in spans):
                row += 1
            spans.append((row, lo, hi))
            for i in group:
                x_of[i] = local_x[i] + shift
                self._row_of[i] = row
        self._row_spans = spans

        orientation, side = self._assign_orientations(n, sheets, direction, self._row_of, helices)

        # Row heights: each row is as tall as a domain box around its tallest element
        max_res_count = max(ss.end - ss.start + 1 for ss in ss_list)
        height = {i: 1.5 + ((ss.end - ss.start + 1) / max_res_count) * 2.5
                  for i, ss in enumerate(ss_list)}

        # A flat helix lies in its own column, just beyond the ends of its two
        # neighbours on its side of the row (relative to the row's centre line)
        def tip(i, end):
            return end * height[i] * (1.2 if ss_list[i].ss_type == 'H' else 1.3) / 2

        flat_y = {i: s * (max(s * tip(j, s) for j in (i - 1, i + 1))
                          + self.FLAT_CLEARANCE + self.FLAT_THICKNESS / 2)
                  for i, s in side.items()}
        n_rows = max(self._row_of.values()) + 1
        half = [max([height[i] * 1.3 for i in range(n) if self._row_of[i] == r]
                    + [abs(y) + self.FLAT_THICKNESS / 2 for i, y in flat_y.items()
                       if self._row_of[i] == r], default=0) + 1.0
                for r in range(n_rows)]
        self._row_y = [0.0]
        for r in range(1, n_rows):
            self._row_y.append(self._row_y[-1] + half[r - 1] + self.ROW_GAP + half[r])
        self._row_half = half

        # Labels follow sequence order
        labels, counts = {}, {'H': 0, 'E': 0}
        for i, ss in enumerate(ss_list):
            counts[ss.ss_type] += 1
            labels[i] = f"{'α' if ss.ss_type == 'H' else 'β'}{counts[ss.ss_type]}"

        self.elements = {}
        for spatial_i, seq_idx in enumerate(sorted(range(n), key=lambda i: (self._row_of[i], x_of[i]))):
            self.elements[spatial_i] = {
                'ss': ss_list[seq_idx],
                'x': x_of[seq_idx],
                'y': self._row_y[self._row_of[seq_idx]],
                'width': 2.0,
                # Height proportional to residue count: 1.5 to 4.0
                'height': height[seq_idx],
                'label': labels[seq_idx],
                'idx': spatial_i,
                'seq_idx': seq_idx,  # index in ss_list (sequence order)
                'orientation': orientation[seq_idx],  # 1 = points up, -1 = down
                'flat': seq_idx in side,
            }
            if seq_idx in side:
                elem = self.elements[spatial_i]
                elem['side'] = side[seq_idx]  # +1 along the top of the row, -1 the bottom
                elem['flat_y'] = elem['y'] + flat_y[seq_idx]  # centre line of the lying helix
                elem['flat_length'] = self.FLAT_LENGTH
                # x direction (-1 left / +1 right) of the N-terminal end: towards the previous element
                elem['n_end'] = -1 if x_of[seq_idx - 1] < x_of[seq_idx] else 1

        self._build_sequence_mapping()
        return in_order

    def _choose_mirrors(self, ss_list, groups, local_x, sheets, direction, helices) -> list:
        """Per group, whether it is drawn mirrored (its left-to-right order reversed).

        Every combination with the first group as is (one flip at a time
        while it helps, for more than 11 groups) is laid out; the one kept
        minimises the crossing pairs of links between groups, then their total
        length, then the number of mirrored groups. Combinations that cannot
        keep a sheet split between groups in sheet order are skipped.
        """
        def score(flags):
            if not self._place_groups(ss_list, groups, local_x, flags, sheets, direction, helices) \
                    and any(flags):
                return None
            return self._domain_link_score() + (sum(flags),)

        k = len(groups)
        if k <= 11:
            candidates = ([False] + [bool((bits >> g) & 1) for g in range(k - 1)]
                          for bits in range(2 ** (k - 1)))
            return min((s, flags) for flags in candidates if (s := score(flags)) is not None)[1]
        flags = [False] * k
        best = score(flags)
        improved = True
        while improved:
            improved = False
            for g in range(1, k):
                trial = flags[:g] + [not flags[g]] + flags[g + 1:]
                s = score(trial)
                if s is not None and s < best:
                    flags, best, improved = trial, s, True
        return flags

    def _domain_link_score(self) -> tuple[int, float]:
        """(crossing pairs, total length) of the links between groups as laid out."""
        self._link_count = {}
        paths = []
        for i in range(len(self.elements) - 1):
            if self._group_of[i] == self._group_of[i + 1]:
                continue
            a = self.elements[self.seq_to_spatial[i]]
            b = self.elements[self.seq_to_spatial[i + 1]]
            x1, y1, _ = self._link_end(a, leaving=True)
            x2, y2, _ = self._link_end(b, leaving=False)
            paths.append(self._domain_link_path(x1, y1, x2, y2, self._link_side(a, True),
                                                self._link_side(b, False),
                                                self._row_of[i], self._row_of[i + 1]))
        self._link_count = {}

        def side(a, b, c):
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

        def cross(p, q, r, t):
            return side(p, q, r) * side(p, q, t) < 0 and side(r, t, p) * side(r, t, q) < 0

        segments = [list(zip(path, path[1:])) for path in paths]
        crossings = sum(any(cross(*u, *v) for u in P for v in Q)
                        for k, P in enumerate(segments) for Q in segments[k + 1:])
        length = sum(np.hypot(q[0] - p[0], q[1] - p[1]) for P in segments for p, q in P)
        return crossings, round(float(length), 6)

    def _keep_sheet_order(self, shift, group, local_x, x_of, sheets) -> float:
        """The shift nearest ``shift`` that keeps every sheet shared with already
        placed groups in sheet order from left to right (None if none does)."""
        shared = []
        for order, closed in sheets:
            mine = [s for s in order if s in group]
            if mine and any(s in x_of for s in order):
                linear = [order[k:] + order[:k] for k in range(len(order))] if closed else [order]
                shared.append((mine, linear + [o[::-1] for o in linear]))
        if not shared:
            return shift

        def in_order(d):
            for mine, allowed in shared:
                x = dict(x_of)
                x.update({s: local_x[s] + d for s in mine})
                drawn = sorted((s for s in allowed[0] if s in x), key=x.get)
                if any(abs(x[a] - x[b]) < 0.1 for a, b in zip(drawn, drawn[1:])):
                    return False
                if not any(drawn == [s for s in o if s in x] for o in allowed):
                    return False
            return True

        step = self.ELEMENT_SPACING / 2
        for k in range(200):
            for d in ((shift,) if k == 0 else (shift + k * step, shift - k * step)):
                if in_order(d):
                    return d
        return None

    def _sheet_model(self, ss_list: list[SecondaryStructure], chain_id: str):
        """(sheets, direction) from the DSSP sheet model; empty without DSSP bridges.

        Open sheets are mirrored so the first strand in sequence lies in the
        left half; the order is otherwise the one from compute_sheets.
        """
        from .sheets import compute_sheets
        try:
            model = compute_sheets(self.protein.structure, chain_id, ss_list,
                                   dssp=self.protein.dssp_classic())
        except Exception as exc:  # no mkdssp (heuristic SS assignment): no sheet model
            print(f"Warning: no sheet model for the diagram ({exc}); strands drawn unpaired")
            return [], {}
        sheets = []
        for sheet in model.sheets:
            order = list(sheet.order)
            if not sheet.closed and order.index(min(order)) > (len(order) - 1) / 2:
                order.reverse()
            sheets.append((order, sheet.closed))
        return sheets, model.direction

    def _assign_orientations(self, n: int, sheets: list, direction: dict, row_of: dict = None,
                             helices: set = frozenset()) -> tuple[dict, dict]:
        """(orientation, side) of every element, by sequence index.

        orientation: +1 up (entered at the bottom, left at the top) / -1 down.
        side: helices drawn lying flat along the top (+1) or bottom (-1) of
        their row, entered and left on that side; upright elements are absent.

        A sheet's strands get sign * direction, so parallel strands point the
        same way; helices and unpaired strands are free. Sheet signs (all
        combinations) and free states (dynamic programming along the chain)
        minimise, in this order:
        * links inside a row that join ends on different sides (unavoidable
          only between two consecutive strands paired parallel, a crossover)
        * flat helices, which only a helix with both neighbours in its row
          may be, to join both its links on one side
        * ends of links to the row above (below) that do not leave the top
          (bottom) end or enter the next element at its bottom (top) end
        Ties: a free upright element points opposite to the element after it;
        the first sheet's first strand in sequence points up.
        """
        row_of = row_of or {}
        sheet_of = {s: k for k, (order, _) in enumerate(sheets) for s in order}
        can_lie = {i for i in helices if 0 < i < n - 1
                   and row_of.get(i - 1, 0) == row_of.get(i, 0) == row_of.get(i + 1, 0)}

        # state (o, side): upright pointing o (side 0), or flat on side (o = 1)
        def ends(state):
            o, side = state
            return (side, side) if side else (-o, o)

        def link_cost(i, a, b):
            """(badness in the row, badness between rows) of i in state a, i+1 in b."""
            up = row_of.get(i + 1, 0) - row_of.get(i, 0)
            if up == 0:
                return int(ends(a)[1] != ends(b)[0]), 0
            want = 1 if up > 0 else -1  # each end bending round its element
            return 0, int(ends(a)[1] != want) + int(ends(b)[0] != -want)

        def solve(signs):
            fixed = {s: signs[sheet_of[s]] * direction.get(s, 1) for s in sheet_of}

            def states(i):
                if i in fixed:
                    return [(fixed[i], 0)]
                return [(1, 0), (-1, 0)] + ([(1, 1), (1, -1)] if i in can_lie else [])

            # cost[s]: (row badness, flats, between-row badness, tie-break) of the
            # best prefix ending in state s
            cost = {s: (0, 0, 0, int(s[0] == -1)) for s in states(0)}
            back = []
            for i in range(1, n):
                new, arg = {}, {}
                for s in states(i):
                    best = None
                    for p, (bad, flats, cross, tie) in cost.items():
                        row_bad, row_cross = link_cost(i - 1, p, s)
                        same = i - 1 not in fixed and not p[1] and not s[1] and s[0] == p[0]
                        c = (bad + row_bad, flats + int(s[1] != 0), cross + row_cross, tie + int(same))
                        if best is None or c < best:
                            best, arg[s] = c, p
                    new[s] = best
                cost = new
                back.append(arg)
            s = min(cost, key=cost.get)
            total = cost[s]
            state = {n - 1: s}
            for i in range(n - 1, 0, -1):
                s = back[i - 1][s]
                state[i - 1] = s
            return total, state

        def result(state):
            return ({i: o for i, (o, _) in state.items()},
                    {i: side for i, (_, side) in state.items() if side})

        m = len(sheets)
        if m == 0:
            return result(solve([])[1])
        first = min(sheets[0][0])

        def score(signs):
            (bad, flats, cross, tie), state = solve(signs)
            return (bad, flats, cross, int(state[first][0] == -1), tie), state

        if m <= 10:
            candidates = ([1 if (bits >> k) & 1 else -1 for k in range(m)] for bits in range(2 ** m))
            return result(min((score(signs) for signs in candidates), key=lambda ss: ss[0])[1])
        # Too many sheets to try every combination: flip one sheet at a time while it helps
        signs = [direction.get(min(order), 1) for order, _ in sheets]
        best = score(signs)
        improved = True
        while improved:
            improved = False
            for k in range(m):
                trial = signs[:k] + [-signs[k]] + signs[k + 1:]
                s = score(trial)
                if s[0] < best[0]:
                    signs, best, improved = trial, s, True
        return result(best[1])

    def _layout_groups(self, n: int) -> list:
        """Sequence indices drawn together: one group per domain, or the whole chain.

        Elements outside every domain join the group of the element before
        them in sequence (the following one at the N-terminus); without any
        domain element they form their own group.
        """
        if not self.domain_grouping or not self.ss_to_domain:
            return [list(range(n))]
        key = [self.ss_to_domain.get(i, -1) for i in range(n)]
        for i in range(1, n):
            if key[i] == -1:
                key[i] = key[i - 1]
        for i in range(n - 2, -1, -1):
            if key[i] == -1:
                key[i] = key[i + 1]
        groups = defaultdict(list)
        for i, k in enumerate(key):
            groups[k].append(i)
        return sorted(groups.values(), key=min)

    def _order_group(self, members: list, sheets: list) -> tuple[list, set]:
        """Left-to-right order of one group's elements.

        Strands of each sheet form a block in sheet order; blocks are ordered by
        their first strand in sequence. Every other element (helix, unpaired
        strand) sits beside the preceding strand in sequence, on the side of
        the following strand, or before the following strand if no strand
        precedes it in this group.

        Returns (order, sheet_starts): sheet_starts are the first strands of
        the 2nd, 3rd... block, which get a little extra space before them.
        """
        member_set = set(members)
        blocks = []
        for order, closed in sheets:
            arc = self._sheet_arc(order, closed, member_set)
            if arc:
                blocks.append(arc)
        blocks.sort(key=min)
        row = [s for block in blocks for s in block]
        pos = {s: k for k, s in enumerate(row)}
        loose = [i for i in members if i not in pos]

        # gap g lies left of row[g] (g == len(row): right of the last strand);
        # left_of[g] / right_of[g]: elements attached to the strand left / right of it,
        # as (distance from that strand along the chain, sequence index)
        left_of, right_of = defaultdict(list), defaultdict(list)
        for i in loose:
            p = max((s for s in pos if s < i), default=None)
            q = min((s for s in pos if s > i), default=None)
            if p is not None:
                k = sum(1 for j in loose if p < j <= i)
                if q is not None and pos[q] < pos[p]:
                    right_of[pos[p]].append((k, i))
                else:
                    left_of[pos[p] + 1].append((k, i))
            elif q is not None:
                k = sum(1 for j in loose if i <= j < q)
                right_of[pos[q]].append((k, i))
            else:  # no strands in this group: sequence order
                left_of[0].append((i, i))

        order = []
        for g in range(len(row) + 1):
            order += [i for _, i in sorted(left_of[g])]
            order += [i for _, i in sorted(right_of[g], reverse=True)]
            if g < len(row):
                order.append(row[g])
        sheet_starts = {block[0] for block in blocks[1:]}
        return order, sheet_starts

    @staticmethod
    def _sheet_arc(order: list, closed: bool, members: set) -> list:
        """The sheet's strands that are in ``members``, in sheet order.

        A barrel split between domains is rotated so each domain's part is one
        contiguous arc, drawn in the same direction in every domain.
        """
        if closed:
            n = len(order)
            start = next((k for k in range(n)
                          if order[k] in members and order[k - 1] not in members), 0)
            order = order[start:] + order[:start]
        return [s for s in order if s in members]

    def _map_ss_to_domains(self, ss_list: list[SecondaryStructure], chain_id: str, domains: list) -> dict:
        """Map each SS element to a domain.

        Returns dict: ss_index -> domain_id (or -1 if not in any domain)

        Supports discontinuous domains by checking if any residue in the SS
        element falls within any of the domain's ranges.
        """
        ss_to_domain = {}

        for i, ss in enumerate(ss_list):
            ss_to_domain[i] = -1  # Default: not in domain

            # Find first domain that overlaps this SS element
            for domain_id, domain in enumerate(domains):
                # Check if SS overlaps with any of domain's ranges
                # (supports discontinuous domains with multiple ranges)
                overlaps = domain.contains_residue(ss.start) or domain.contains_residue(ss.end)
                if overlaps:
                    ss_to_domain[i] = domain_id
                    break

        return ss_to_domain

    def _group_ss_by_domain(self, ss_list: list[SecondaryStructure], ss_to_domain: dict, domains: list) -> dict:
        """Group SS elements by domain.

        Returns dict: domain_id -> list of ss_indices in that domain
        """
        domain_groups = {}

        for i, domain_id in ss_to_domain.items():
            if domain_id != -1:
                if domain_id not in domain_groups:
                    domain_groups[domain_id] = []
                domain_groups[domain_id].append(i)

        return domain_groups

    def _build_sequence_mapping(self) -> None:
        """Build mapping from sequence index to spatial index."""
        self.seq_to_spatial = {}
        for spatial_i, elem in self.elements.items():
            seq_idx = elem.get('seq_idx', spatial_i)
            self.seq_to_spatial[seq_idx] = spatial_i

    def _draw_loops(self, ss_list: list[SecondaryStructure]) -> None:
        """Draw loops connecting consecutive secondary structures in SEQUENCE order.

        Elements are arranged spatially (by 3D position) but connections follow the
        amino acid sequence order, so loops go α1→α2→α3... not by spatial position.

        Draws routed links for domain transitions and U-loops for within-domain connections.
        """
        self._link_count = {}  # links drawn per gap between rows

        # Connect adjacent elements in SEQUENCE order
        for seq_i in range(len(ss_list) - 1):
            # Find spatial positions for sequence indices seq_i and seq_i+1
            if seq_i not in self.seq_to_spatial or seq_i + 1 not in self.seq_to_spatial:
                continue

            spatial_i = self.seq_to_spatial[seq_i]
            spatial_j = self.seq_to_spatial[seq_i + 1]

            elem_i = self.elements[spatial_i]
            elem_j = self.elements[spatial_j]

            x1, y1, out1 = self._link_end(elem_i, leaving=True)
            x2, y2, out2 = self._link_end(elem_j, leaving=False)

            # Pencil: helix-top caps the loop should visibly reach into
            caps = [c for c in (self._pencil_top_cap(elem_i, x1, y1),
                                self._pencil_top_cap(elem_j, x2, y2)) if c]

            # Check if crossing domain boundary
            domain_i = self.ss_to_domain.get(seq_i, -1) if self.ss_to_domain else -1
            domain_j = self.ss_to_domain.get(seq_i + 1, -1) if self.ss_to_domain else -1

            # Pencil with domains: loops in a domain take its colour, links between domains are black
            color = INK
            if self.style == 'pencil' and self.domain_colors and self.ss_to_domain:
                color = '#000000'
                domains = self.protein.get_domains(elem_i['ss'].chain)
                if domain_i == domain_j and 0 <= domain_i < len(domains):
                    color = self.domain_colors.get(domains[domain_i].name, {}).get('E', color)

            if self._group_of[seq_i] != self._group_of[seq_i + 1]:
                # Between layout groups (domains): route between the rows
                self._draw_domain_link(x1, y1, x2, y2, self._link_side(elem_i, True),
                                       self._link_side(elem_j, False), caps,
                                       self._row_of[seq_i], self._row_of[seq_i + 1],
                                       dashed=domain_i != domain_j, color=color)
            else:
                # Within domain: draw U-loop
                # Pass element centers for proper curve direction calculation
                self._draw_u_loop(x1, y1, x2, y2, elem_i['y'], elem_j['y'], caps,
                                  out1=out1, out2=out2, color=color)

    @staticmethod
    def _link_side(elem: dict, leaving: bool) -> int:
        """Side (+1 top / -1 bottom) of the row a link leaves (enters) an element on."""
        if elem.get('flat'):
            return elem['side']
        ori = elem.get('orientation', 1)
        return ori if leaving else -ori

    @staticmethod
    def _link_end(elem: dict, leaving: bool):
        """(x, y, out) where a link leaves (enters) an element: the middle of its top
        or bottom end, out None; for a flat helix its left (out -1) or right
        (out +1) end, the N-terminal end facing the previous element."""
        if elem.get('flat'):
            out = -elem['n_end'] if leaving else elem['n_end']
            return elem['x'] + out * elem['flat_length'] / 2, elem['flat_y'], out
        h = elem['height'] * (1.2 if elem['ss'].ss_type == 'H' else 1.3)
        return elem['x'], elem['y'] + TopologyVisualizer._link_side(elem, leaving) * h / 2, None

    def _pencil_top_cap(self, elem: dict, x_anchor: float, y_anchor: float):
        """(cx, cy, rx, ry) of a pencil helix's top cap if the loop anchors there
        (a flat helix lies turned clockwise: its top cap is its right end)."""
        if self.style != 'pencil' or elem['ss'].ss_type != 'H':
            return None
        w = elem['width'] * self._PENCIL_WIDTH_FACTOR['H']
        if elem.get('flat'):
            if x_anchor <= elem['x']:
                return None
            return (x_anchor, y_anchor, w * 0.18, w / 2)
        if y_anchor <= elem['y']:
            return None
        return (elem['x'], y_anchor, w / 2, w * 0.18)

    def _draw_u_loop(self, x1, y1, x2, y2, elem_center_y1=None, elem_center_y2=None, caps=(),
                     out1=None, out2=None, color=INK):
        """Draw a U-shaped loop from element i to element j.

        The curve direction is determined by whether anchor points are above or
        below their element centers, accounting for both flow direction and
        element positions at different Y levels.

        Args:
            x1, y1: Start anchor point
            x2, y2: End anchor point
            elem_center_y1: Y center of start element (for relative position calc)
            elem_center_y2: Y center of end element (for relative position calc)
            out1, out2: x direction (-1 / +1) a flat helix's end faces; the loop
                leaves (enters) it horizontally. None: vertically
            color: pencil stroke colour
        """
        dx = x2 - x1
        dy = y2 - y1

        # Determine if anchor points are above or below their element centers
        # This tells us if we're exiting/entering from top or bottom
        if elem_center_y1 is not None and elem_center_y2 is not None:
            anchor1_above_center = y1 > elem_center_y1
            anchor2_above_center = y2 > elem_center_y2

            # Both anchors above their centers → curve UP
            # Both anchors below their centers → curve DOWN
            # Mixed → use the start anchor direction
            if anchor1_above_center and anchor2_above_center:
                base_direction = 1  # UP
            elif not anchor1_above_center and not anchor2_above_center:
                base_direction = -1  # DOWN
            else:
                # Mixed: use start anchor direction
                base_direction = 1 if anchor1_above_center else -1
        else:
            # Fallback: use average Y position
            avg_y = (y1 + y2) / 2
            base_direction = 1 if avg_y > 0 else -1

        # Curve direction is determined purely by anchor positions
        # No reversal needed for flow direction - we always bulge away from elements
        u_direction = base_direction

        # Distance for arc bulge - scales with horizontal distance
        arc_height = max(1.2, abs(dx) * 0.25)

        # For connections with significant Y difference, reduce bulge
        if abs(dy) > 5:
            arc_height = max(0.8, abs(dx) * 0.15)

        # Control points for U-shaped curve (pencil leaves the element vertically)
        lean = 0.0 if self.style == 'pencil' else 0.2
        ctrl1_x = x1 + dx * lean
        ctrl1_y = y1 + u_direction * arc_height
        if out1 is not None:
            ctrl1_x, ctrl1_y = x1 + out1 * arc_height, y1

        ctrl2_x = x2 - dx * lean
        ctrl2_y = y2 + u_direction * arc_height
        if out2 is not None:
            ctrl2_x, ctrl2_y = x2 + out2 * arc_height, y2

        # Draw cubic bezier curve
        t = np.linspace(0, 1, 60)
        bx = (1-t)**3 * x1 + 3*(1-t)**2*t * ctrl1_x + 3*(1-t)*t**2 * ctrl2_x + t**3 * x2
        by = (1-t)**3 * y1 + 3*(1-t)**2*t * ctrl1_y + 3*(1-t)*t**2 * ctrl2_y + t**3 * y2

        lw = 1.2 if self.style == 'pencil' else (1.8 if self.style == 'modern' else 1.5)
        alpha = 0.85 if self.style == 'pencil' else (0.75 if self.style == 'modern' else 0.7)

        if self.style == 'pencil':
            seed = int(abs(x1 * 137 + x2 * 89)) % 99991
            rng = np.random.default_rng(seed)
            draw_pencil_loop(self.ax, bx, by, linewidth=1.6 * self.PENCIL_OUTLINE_SCALE,
                             alpha=0.75, caps=caps, rng=rng, color=color)
        else:
            self.ax.plot(bx, by, color=self._style_loop_color, linewidth=lw, zorder=1,
                        solid_capstyle='round', alpha=alpha)

    def _draw_domain_link(self, x1, y1, x2, y2, exit_side, entry_side, caps=(),
                          row1=0, row2=0, dashed=True, color=INK):
        """Link between layout groups (domains), routed between the rows.

        Leaves element i vertically on its exit side (+1 top, -1 bottom) into
        the gap next to its row, and enters element j vertically from the gap
        on its entry side. If those are different gaps, the link changes gap
        along a vertical clear of every group in the rows it passes. Each
        link gets its own lane within a gap; a link straight up (or down)
        into the gap and on into the next element is a single vertical line.
        ``color``: pencil stroke colour.
        """
        bx, by = self._rounded_path(
            self._domain_link_path(x1, y1, x2, y2, exit_side, entry_side, row1, row2), radius=0.8)

        if self.style == 'pencil':
            seed = int(abs(x1 * 137 + x2 * 89)) % 99991
            rng = np.random.default_rng(seed)
            draw_pencil_loop(self.ax, bx, by, linewidth=2.0 * self.PENCIL_OUTLINE_SCALE,
                             alpha=0.78, caps=caps, rng=rng, color=color)
        else:
            self.ax.plot(bx, by, color='#000000' if dashed else self._style_loop_color,
                         linewidth=3.0 if dashed else 1.8, zorder=1,
                         linestyle='--' if dashed else '-', alpha=0.8, solid_capstyle='round')

    def _domain_link_path(self, x1, y1, x2, y2, exit_side, entry_side, row1, row2) -> list:
        """Corner points of a link between layout groups (see _draw_domain_link);
        takes a new lane in each gap it runs along."""
        gap1 = row1 + (1 if exit_side == 1 else 0)
        gap2 = row2 + (1 if entry_side == 1 else 0)
        if gap1 == gap2 and abs(x1 - x2) < 1e-6:
            pts = [(x1, y1), (x2, y2)]
        else:
            lane1 = self._lane_y(gap1)
            if gap1 == gap2:
                pts = [(x1, y1), (x1, lane1), (x2, lane1), (x2, y2)]
            else:
                lane2 = self._lane_y(gap2)
                xv = self._clear_column(min(gap1, gap2), max(gap1, gap2), x1, x2)
                pts = [(x1, y1), (x1, lane1), (xv, lane1), (xv, lane2), (x2, lane2), (x2, y2)]
        # drop zero-length segments and straight-through corners
        simple = [pts[0]]
        for p, q in zip(pts[1:], pts[2:] + [None]):
            o = simple[-1]
            if abs(p[0] - o[0]) + abs(p[1] - o[1]) < 1e-6:
                continue
            if q is not None and (abs(o[0] - p[0]) < 1e-6 and abs(p[0] - q[0]) < 1e-6
                                  or abs(o[1] - p[1]) < 1e-6 and abs(p[1] - q[1]) < 1e-6):
                continue
            simple.append(p)
        return simple

    def _lane_y(self, gap: int) -> float:
        """y of a new lane in gap ``gap`` (gap g lies below row g, above row g - 1)."""
        k = self._link_count[gap] = self._link_count.get(gap, -1) + 1
        rows = len(self._row_y)
        if gap == 0:  # below the bottom row
            return self._row_y[0] - self._row_half[0] - 1.0 - 0.7 * k
        # above row gap - 1: clear of that row's domain labels
        top = self._row_y[gap - 1] + self._row_half[gap - 1]
        if gap == rows:
            return top + 1.8 + 0.7 * k
        return min(top + 1.6 + 0.7 * k, self._row_y[gap] - self._row_half[gap] - 0.5)

    def _clear_column(self, gap_lo: int, gap_hi: int, x1: float, x2: float) -> float:
        """An x where a vertical from gap_lo to gap_hi meets no group in the rows between."""
        spans = [(lo, hi) for r, lo, hi in self._row_spans if gap_lo <= r < gap_hi]

        def clear(x):
            return all(not (lo < x < hi) for lo, hi in spans)

        candidates = [x2, x1] + [e for lo, hi in spans for e in (lo, hi)]
        if spans:
            candidates += [min(lo for lo, _ in spans) - 1.0, max(hi for _, hi in spans) + 1.0]
        return min((x for x in candidates if clear(x)),
                   key=lambda x: (abs(x - x1) + abs(x - x2), abs(x - x2)))

    @staticmethod
    def _rounded_path(pts, radius):
        """Polyline through ``pts`` with corners rounded by quadratic arcs."""
        pts = [np.asarray(p, dtype=float) for p in pts]
        xs, ys = [pts[0][0]], [pts[0][1]]
        t = np.linspace(0, 1, 12)[:, None]
        for prev, corner, nxt in zip(pts, pts[1:], pts[2:]):
            d_in, d_out = corner - prev, nxt - corner
            r = min(radius, np.linalg.norm(d_in) / 2, np.linalg.norm(d_out) / 2)
            a = corner - d_in / (np.linalg.norm(d_in) or 1) * r
            b = corner + d_out / (np.linalg.norm(d_out) or 1) * r
            arc = (1 - t) ** 2 * a + 2 * (1 - t) * t * corner + t ** 2 * b
            xs += list(arc[:, 0])
            ys += list(arc[:, 1])
        xs.append(pts[-1][0])
        ys.append(pts[-1][1])
        return np.array(xs), np.array(ys)

    def _draw_elements(self, ss_list: list[SecondaryStructure]) -> None:
        """Draw secondary structure elements."""
        for elem in self.elements.values():
            ss = elem['ss']
            if ss.ss_type == 'H':
                self._draw_helix(elem)
            elif ss.ss_type == 'E':
                self._draw_sheet(elem)

    def _draw_helix(self, elem: dict) -> None:
        """Draw a helix — dispatches to style-specific implementation."""
        if elem.get('flat'):
            self._draw_flat_helix(elem)
        elif self.style == 'classic':
            self._draw_helix_classic(elem)
        elif self.style == 'pencil':
            self._draw_helix_pencil(elem)
        else:
            self._draw_helix_modern(elem)

    def _draw_helix_label_and_residues(self, elem: dict, x, y, h, color) -> None:
        """Shared: draw label and residue numbers for a helix."""
        ss = elem['ss']
        orientation = elem.get('orientation', 1)
        label = elem['label']

        self.ax.text(x, y, label, ha='center', va='center',
                    fontsize=9, fontweight='bold', zorder=12, **self._name_colours(color))

        if orientation == 1:
            self.ax.text(x, y - h/2 - 0.4, str(ss.start),
                        ha='center', va='top', fontsize=9, color='black', zorder=12)
            self.ax.text(x, y + h/2 + 0.4, str(ss.end),
                        ha='center', va='bottom', fontsize=9, color='black', zorder=12)
        else:
            self.ax.text(x, y + h/2 + 0.4, str(ss.start),
                        ha='center', va='bottom', fontsize=9, color='black', zorder=12)
            self.ax.text(x, y - h/2 - 0.4, str(ss.end),
                        ha='center', va='top', fontsize=9, color='black', zorder=12)

    def _draw_helix_modern(self, elem: dict) -> None:
        """Draw helix in modern 3D metallic style."""
        x = elem['x']
        y = elem['y']
        w = elem['width'] * 0.7
        h = elem['height'] * 1.2
        color = self._get_element_color(elem, 'H')
        edge_color = self._get_edge_color(elem, 'H')

        # Use teal as base, respect domain color
        base_color = color if self.domain_colors else '#5BB8C4'
        edge = edge_color if self.domain_colors else '#2A7A88'

        # Main cylinder body
        cylinder = mpatches.FancyBboxPatch(
            (x - w/2, y - h/2), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.3",
            facecolor=base_color, edgecolor=edge, linewidth=2, zorder=10
        )
        self.ax.add_patch(cylinder)

        # Left highlight strip (30% width, white, semi-transparent)
        highlight = mpatches.FancyBboxPatch(
            (x - w/2, y - h/2), w * 0.30, h,
            boxstyle="round,pad=0.02,rounding_size=0.3",
            facecolor='white', edgecolor='none', linewidth=0,
            alpha=0.35, zorder=10.5
        )
        self.ax.add_patch(highlight)

        # Bottom cap ellipse
        bottom_cap = mpatches.Ellipse(
            (x, y - h/2), w, w * 0.5,
            facecolor=base_color, edgecolor=edge, linewidth=2, zorder=9
        )
        self.ax.add_patch(bottom_cap)

        # Top cap ellipse - slightly lighter
        top_cap = mpatches.Ellipse(
            (x, y + h/2), w, w * 0.5,
            facecolor='#A8DDE5', edgecolor=edge, linewidth=2, zorder=11
        )
        self.ax.add_patch(top_cap)

        # Small specular gloss ellipse
        gloss = mpatches.Ellipse(
            (x - w * 0.15, y + h * 0.35), w * 0.22, w * 0.10,
            facecolor='white', edgecolor='none', alpha=0.5, zorder=12
        )
        self.ax.add_patch(gloss)

        self._draw_helix_label_and_residues(elem, x, y, h, base_color)

    def _draw_helix_classic(self, elem: dict) -> None:
        """Draw helix in classic dome-topped cylinder style."""
        x = elem['x']
        y = elem['y']
        w = elem['width'] * 0.7
        h = elem['height'] * 1.2
        color = self._get_element_color(elem, 'H')
        edge_color = self._get_edge_color(elem, 'H')

        base_color = color if self.domain_colors else '#6BAED6'
        edge = edge_color if self.domain_colors else '#2171B5'

        # Main body
        cylinder = mpatches.FancyBboxPatch(
            (x - w/2, y - h/2), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.2",
            facecolor=base_color, edgecolor=edge, linewidth=2, zorder=10
        )
        self.ax.add_patch(cylinder)

        # Bottom cap
        bottom_cap = mpatches.Ellipse(
            (x, y - h/2), w * 0.9, w * 0.45,
            facecolor=base_color, edgecolor=edge, linewidth=2, zorder=9
        )
        self.ax.add_patch(bottom_cap)

        # Top dome - larger, lighter color
        top_cap = mpatches.Ellipse(
            (x, y + h/2), w * 0.9, w * 0.45,
            facecolor='#BDD7EE', edgecolor=edge, linewidth=2, zorder=11
        )
        self.ax.add_patch(top_cap)

        self._draw_helix_label_and_residues(elem, x, y, h, base_color)

    def _draw_helix_pencil(self, elem: dict) -> None:
        """Draw helix in pencil style using pencil_elements hatching engine."""
        x = elem['x']
        y = elem['y']
        w = elem['width'] * self._PENCIL_WIDTH_FACTOR['H']
        h = elem['height'] * 1.2
        label = elem['label']

        seed = int(abs(x * 137 + y * 89)) % 99991
        rng = np.random.default_rng(seed)
        outline_colour, hatch_colour = self._highlight_colour(elem)
        draw_pencil_cylinder(self.ax, cx=x, cy=y, width=w, height=h,
                             jitter=0.006, smear=False, hatch_alpha=0.35,
                             show_bottom=True, outline_scale=self.PENCIL_OUTLINE_SCALE,
                             color=outline_colour, hatch_color=hatch_colour, rng=rng)

        self._pencil_name_texts.append(self.ax.text(
            x, y, label, ha='center', va='center',
            color='#1a1a1a', zorder=14, **self._PENCIL_NAME_FONT))
        self._draw_pencil_residue_numbers(elem, w, h)

    def _draw_flat_helix(self, elem: dict) -> None:
        """A helix lying flat along the top or bottom of its row (all styles).

        The cylinder is drawn turned clockwise, its top cap at the right end;
        the residue numbers sit beyond each end's outer corner, away from the
        row, the N-terminal one at the end facing the previous element.
        """
        x, y, ss = elem['x'], elem['flat_y'], elem['ss']
        length, t = elem['flat_length'], self.FLAT_THICKNESS
        if self.style == 'pencil':
            rng = np.random.default_rng(int(abs(x * 137 + y * 89)) % 99991)
            outline_colour, hatch_colour = self._highlight_colour(elem)
            draw_pencil_cylinder(_TurnedAxes(self.ax, x, y), cx=x, cy=y, width=t, height=length,
                                 jitter=0.006, smear=False, hatch_alpha=0.35,
                                 show_bottom=True, outline_scale=self.PENCIL_OUTLINE_SCALE,
                                 color=outline_colour, hatch_color=hatch_colour, rng=rng)
            self._pencil_name_texts.append(self.ax.text(
                x, y, elem['label'], ha='center', va='center',
                color='#1a1a1a', zorder=14, **self._PENCIL_NAME_FONT))
            num_font = dict(color='#2a2a2a', **self._PENCIL_NUM_FONT)
        else:
            color = self._get_element_color(elem, 'H')
            edge_color = self._get_edge_color(elem, 'H')
            modern = self.style != 'classic'
            base = color if self.domain_colors else ('#5BB8C4' if modern else '#6BAED6')
            edge = edge_color if self.domain_colors else ('#2A7A88' if modern else '#2171B5')
            cap = (t * 0.5, t) if modern else (t * 0.45, t * 0.9)
            self.ax.add_patch(mpatches.FancyBboxPatch(
                (x - length / 2, y - t / 2), length, t,
                boxstyle=f"round,pad=0.02,rounding_size={0.3 if modern else 0.2}",
                facecolor=base, edgecolor=edge, linewidth=2, zorder=10))
            if modern:  # upper highlight strip
                self.ax.add_patch(mpatches.FancyBboxPatch(
                    (x - length / 2, y + t / 2 - t * 0.30), length, t * 0.30,
                    boxstyle="round,pad=0.02,rounding_size=0.3",
                    facecolor='white', edgecolor='none', linewidth=0, alpha=0.35, zorder=10.5))
            self.ax.add_patch(mpatches.Ellipse((x - length / 2, y), *cap, facecolor=base,
                                               edgecolor=edge, linewidth=2, zorder=9))
            self.ax.add_patch(mpatches.Ellipse((x + length / 2, y), *cap,
                                               facecolor='#A8DDE5' if modern else '#BDD7EE',
                                               edgecolor=edge, linewidth=2, zorder=11))
            self.ax.text(x, y, elem['label'], ha='center', va='center', fontsize=9,
                         fontweight='bold', zorder=12, **self._name_colours(base))
            num_font = dict(color='black', fontsize=9)
        side = elem['side']
        for resnum, end in ((ss.start, elem['n_end']), (ss.end, -elem['n_end'])):
            text = self.ax.text(x + end * length / 2, y + side * (t / 2 + 0.2), str(resnum),
                                ha='left' if end > 0 else 'right',
                                va='bottom' if side > 0 else 'top', zorder=14, **num_font)
            if self.style == 'pencil':
                self._pencil_num_texts.append(text)

    def _highlight_colour(self, elem: dict):
        """(outline, shading) colours: highlighted elements stand out, elements of a
        shown domain take its colour, others draw in graphite (None)."""
        highlight = getattr(self, 'highlight_elements', None)
        if highlight and elem.get('seq_idx') in highlight:
            return self.HIGHLIGHT_COLOR, self.HIGHLIGHT_HATCH_COLOR
        if self.domain_colors and self.ss_to_domain:
            domain_id = self.ss_to_domain.get(elem['seq_idx'], -1)
            domains = self.protein.get_domains(elem['ss'].chain)
            if 0 <= domain_id < len(domains) and domains[domain_id].name in self.domain_colors:
                colour = self.domain_colors[domains[domain_id].name][elem['ss'].ss_type]
                return colour, colour
        return None, None

    def _draw_pencil_residue_numbers(self, elem: dict, w: float, h: float) -> None:
        """Residue numbers to the right of each element end.

        Loops leave the end vertically, so at tip level they are still on the
        centre line; a side label never meets its own loop.  Always using the
        right side means each gap only holds one element's labels.
        """
        x, y, ss = elem['x'], elem['y'], elem['ss']
        orientation = elem.get('orientation', 1)
        for resnum, y_tip in ((ss.start, y - orientation * h / 2),
                              (ss.end, y + orientation * h / 2)):
            self._pencil_num_texts.append(self.ax.text(
                x + w / 2 + 0.08, y_tip, str(resnum), ha='left', va='center',
                color='#2a2a2a', zorder=14, **self._PENCIL_NUM_FONT))

    def _draw_sheet(self, elem: dict) -> None:
        """Draw a sheet — dispatches to style-specific implementation."""
        if self.style == 'classic':
            self._draw_sheet_classic(elem)
        elif self.style == 'pencil':
            self._draw_sheet_pencil(elem)
        else:
            self._draw_sheet_modern(elem)

    def _arrow_points(self, x, y, w, h, orientation, head_ratio=1.2):
        """Compute arrow polygon points. orientation=1 points up, -1 points down."""
        arrow_body_w = w * 0.65
        arrow_head_w = w * head_ratio
        arrow_head_h = h * 0.2
        if orientation == 1:
            return [
                (x - arrow_body_w/2, y - h/2),
                (x - arrow_body_w/2, y + h/2 - arrow_head_h),
                (x - arrow_head_w/2, y + h/2 - arrow_head_h),
                (x, y + h/2),
                (x + arrow_head_w/2, y + h/2 - arrow_head_h),
                (x + arrow_body_w/2, y + h/2 - arrow_head_h),
                (x + arrow_body_w/2, y - h/2),
            ]
        else:
            return [
                (x - arrow_body_w/2, y + h/2),
                (x - arrow_body_w/2, y - h/2 + arrow_head_h),
                (x - arrow_head_w/2, y - h/2 + arrow_head_h),
                (x, y - h/2),
                (x + arrow_head_w/2, y - h/2 + arrow_head_h),
                (x + arrow_body_w/2, y - h/2 + arrow_head_h),
                (x + arrow_body_w/2, y + h/2),
            ]

    def _draw_sheet_label_and_residues(self, elem, x, y, h, color) -> None:
        """Shared: draw label and residue numbers for a sheet."""
        ss = elem['ss']
        orientation = elem.get('orientation', 1)
        label = elem['label']

        self.ax.text(x, y - h*0.1, label, ha='center', va='center',
                    fontsize=9, fontweight='bold', zorder=12, **self._name_colours(color))

        if orientation == 1:
            self.ax.text(x, y - h/2 - 0.4, str(ss.start),
                        ha='center', va='top', fontsize=9, color='black', zorder=12)
            self.ax.text(x, y + h/2 + 0.4, str(ss.end),
                        ha='center', va='bottom', fontsize=9, color='black', zorder=12)
        else:
            self.ax.text(x, y + h/2 + 0.4, str(ss.start),
                        ha='center', va='bottom', fontsize=9, color='black', zorder=12)
            self.ax.text(x, y - h/2 - 0.4, str(ss.end),
                        ha='center', va='top', fontsize=9, color='black', zorder=12)

    def _draw_sheet_modern(self, elem: dict) -> None:
        """Draw sheet in modern warm-orange style."""
        x = elem['x']
        y = elem['y']
        w = elem['width'] * 0.8
        h = elem['height'] * 1.3
        color = self._get_element_color(elem, 'E')
        edge_color = self._get_edge_color(elem, 'E')
        orientation = elem.get('orientation', 1)

        base_color = color if self.domain_colors else '#C0623A'
        edge = edge_color if self.domain_colors else '#7A3018'

        points = self._arrow_points(x, y, w, h, orientation, head_ratio=1.2)
        arrow = Polygon(points, facecolor=base_color, edgecolor=edge, linewidth=2, zorder=10)
        self.ax.add_patch(arrow)

        # Left-edge highlight strip inside body
        body_w = w * 0.65
        highlight_pts = [
            (x - body_w/2, y - h/2),
            (x - body_w/2 + body_w*0.15, y - h/2),
            (x - body_w/2 + body_w*0.15, y + h/2 - h*0.2),
            (x - body_w/2, y + h/2 - h*0.2),
        ]
        hl = Polygon(highlight_pts, facecolor='white', edgecolor='none', alpha=0.3, zorder=10.5)
        self.ax.add_patch(hl)

        self._draw_sheet_label_and_residues(elem, x, y, h, base_color)

    def _draw_sheet_classic(self, elem: dict) -> None:
        """Draw sheet in classic blue infographic style."""
        x = elem['x']
        y = elem['y']
        w = elem['width'] * 0.8
        h = elem['height'] * 1.3
        color = self._get_element_color(elem, 'E')
        edge_color = self._get_edge_color(elem, 'E')
        orientation = elem.get('orientation', 1)

        base_color = color if self.domain_colors else '#2171B5'
        edge = edge_color if self.domain_colors else '#08519C'

        points = self._arrow_points(x, y, w, h, orientation, head_ratio=1.3)
        arrow = Polygon(points, facecolor=base_color, edgecolor=edge, linewidth=2, zorder=10)
        self.ax.add_patch(arrow)

        self._draw_sheet_label_and_residues(elem, x, y, h, base_color)

    def _draw_sheet_pencil(self, elem: dict) -> None:
        """Draw sheet in pencil style using pencil_elements hatching engine."""
        x = elem['x']
        y = elem['y']
        w = elem['width'] * self._PENCIL_WIDTH_FACTOR['E']
        h = elem['height'] * 1.3
        orientation = elem.get('orientation', 1)
        label = elem['label']

        seed = int(abs(x * 137 + y * 89)) % 99991
        rng = np.random.default_rng(seed)
        outline_colour, hatch_colour = self._highlight_colour(elem)
        draw_pencil_arrow(self.ax, cx=x, cy=y, width=w, height=h,
                          direction=orientation, jitter=0.006, smear=False, hatch_alpha=0.40,
                          outline_scale=self.PENCIL_OUTLINE_SCALE,
                          color=outline_colour, hatch_color=hatch_colour, rng=rng)

        self._pencil_name_texts.append(self.ax.text(
            x, y - h*0.1, label, ha='center', va='center',
            color='#2c2c2c', zorder=14, **self._PENCIL_NAME_FONT))
        self._draw_pencil_residue_numbers(elem, w, h)

    def _draw_termini(self, ss_list: list[SecondaryStructure]) -> None:
        """Draw N and C terminus labels with connecting squiggle.

        Labels are placed just outside the actual terminus anchor points
        (where the loop connections start/end). A wavy squiggle connects them.
        """
        if not self.elements:
            return

        # Find elements with min and max sequence indices (first and last in sequence)
        first_elem = min(self.elements.values(), key=lambda e: e['seq_idx'])
        last_elem = max(self.elements.values(), key=lambda e: e['seq_idx'])

        # Calculate N terminus position (anchor point of first element)
        first_ori = first_elem.get('orientation', 1)
        first_height = first_elem['height'] * (1.2 if first_elem['ss'].ss_type == 'H' else 1.3)
        # N terminus connects to the entrance of first element
        # If ori=1, entrance is at bottom (-height/2), if ori=-1, entrance is at top (+height/2)
        n_anchor_y = first_elem['y'] - (first_height / 2 if first_ori == 1 else -first_height / 2)
        # Place label 1.2 units away to avoid overlapping residue numbers (which are at 0.4 units)
        n_label_y = n_anchor_y - 1.8 if first_ori == 1 else n_anchor_y + 1.8  # Place label outside
        n_x = first_elem['x']
        n_y = n_anchor_y

        # Calculate C terminus position (anchor point of last element)
        last_ori = last_elem.get('orientation', 1)
        last_height = last_elem['height'] * (1.2 if last_elem['ss'].ss_type == 'H' else 1.3)
        # C terminus connects to the exit of last element
        # If ori=1, exit is at top (+height/2), if ori=-1, exit is at bottom (-height/2)
        c_anchor_y = last_elem['y'] + (last_height / 2 if last_ori == 1 else -last_height / 2)
        # Place label 1.2 units away to avoid overlapping residue numbers (which are at 0.4 units)
        c_label_y = c_anchor_y + 1.8 if last_ori == 1 else c_anchor_y - 1.8  # Place label outside
        c_x = last_elem['x']
        c_y = c_anchor_y

        # Draw N and C labels — no squiggle, just placed with enough clearance
        self.ax.text(n_x, n_label_y, 'N', ha='center', va='center',
                    fontsize=12, fontweight='bold', color='#000000',
                    zorder=15)

        self.ax.text(c_x, c_label_y, 'C', ha='center', va='center',
                    fontsize=12, fontweight='bold', color='#000000',
                    zorder=15)

    def _draw_terminus_squiggle(self, x1, y1, x2, y2):
        """Draw a wavy squiggle connecting label to amino acid.

        Creates a decorative wavy line from the terminus label to the actual
        entrance/exit point of the first/last secondary structure element.
        """
        # Create a wavy vertical or diagonal line
        dy = y2 - y1
        dx = x2 - x1

        # Number of waves in the squiggle
        num_waves = 2
        wave_amplitude = 0.3  # How far the squiggle wavers side-to-side

        # Create parametric curve
        t = np.linspace(0, 1, 100)
        x_path = []
        y_path = []

        for ti in t:
            # Linear interpolation for main direction
            x_i = x1 + dx * ti
            y_i = y1 + dy * ti

            # Add wavy perpendicular displacement
            wave_amount = np.sin(ti * np.pi * num_waves) * wave_amplitude

            # If mostly vertical, wave in x direction; if mostly horizontal, wave in y
            if abs(dy) > abs(dx):
                x_i += wave_amount
            else:
                y_i += wave_amount

            x_path.append(x_i)
            y_path.append(y_i)

        # Draw the wavy squiggle line
        self.ax.plot(x_path, y_path, color='#000000', linewidth=1.5, zorder=2,
                    alpha=0.6)

    def _calculate_figure_size(self) -> tuple[float, float]:
        """Calculate figure size based on the extent of the topology.

        Returns (width, height) in inches, automatically sized to fit the content.
        """
        if not self.elements:
            return (14, 9)

        xs = [e['x'] for e in self.elements.values()]
        ys = [e['y'] for e in self.elements.values()]

        # Calculate horizontal extent
        x_min, x_max = min(xs), max(xs)
        x_range = x_max - x_min if x_max > x_min else 1
        y_range = max(ys) - min(ys)

        # Scale width proportionally to coordinate range for consistent visual density.
        # Lower SCALE = tighter packing. Calibrated: 0.20 in/unit gives compact figures.
        SCALE = 0.20  # inches per coord unit
        width = max(5, min(28, (x_range + 2.6) * SCALE))
        # must be tall enough (stacked domain rows too); bbox_inches='tight' crops the rest
        height = max(5, width, min(28, (y_range + 16) * SCALE))

        return (width, height)

    def _format_plot(self, chain: str) -> None:
        """Format the plot."""
        # Limits cover everything drawn in data coordinates: elements, loops and
        # domain boxes (lines and patches), plus text anchors padded by about a
        # line of text (labels, residue numbers, N/C, domain names)
        if self.elements:
            xs, ys = [], []
            for e in self.elements.values():
                h = e['height'] * 1.3 / 2
                xs += [e['x'] - e['width'] / 2, e['x'] + e['width'] / 2]
                ys += [e['y'] - h, e['y'] + h]
                if e.get('flat'):
                    xs += [e['x'] - e['flat_length'] / 2, e['x'] + e['flat_length'] / 2]
                    ys += [e['flat_y'] - self.FLAT_THICKNESS / 2, e['flat_y'] + self.FLAT_THICKNESS / 2]
            self.ax.relim()
            if np.all(np.isfinite(self.ax.dataLim.get_points())):
                (dx0, dy0), (dx1, dy1) = self.ax.dataLim.get_points()
                xs += [dx0, dx1]
                ys += [dy0, dy1]
            for t in self.ax.texts:
                if isinstance(t, Annotation):
                    continue  # legend, placed in axes coordinates below the plot
                tx, ty = t.get_position()
                pad_x = 0.35 * len(t.get_text()) + 0.3
                xs += [tx - pad_x, tx + pad_x]
                ys += [ty - 0.9, ty + 0.9]
            margin = 0.4
            x_min, x_max = min(xs) - margin, max(xs) + margin
            y_min, y_max = min(ys) - margin, max(ys) + margin

            # Ensure minimum size (but keep it tight)
            if x_max - x_min < 10:
                mid = (x_max + x_min) / 2
                x_min, x_max = mid - 5, mid + 5

            self.ax.set_xlim(x_min, x_max)
            self.ax.set_ylim(y_min, y_max)
        else:
            self.ax.set_xlim(-10, 10)
            self.ax.set_ylim(-6, 6)

        self.ax.set_aspect('equal')
        self.ax.axis('off')

        # Style-specific background and title (a comparison figure labels its own panels)
        show_title = getattr(self, 'show_title', True)
        if self.style == 'pencil':
            if show_title:
                self.ax.set_title(f'Protein Topology - Chain {chain}',
                                 fontsize=13, fontweight='bold', fontfamily='serif', pad=8)
        else:
            self.fig.patch.set_facecolor('white')
            self.ax.set_facecolor('white')
            if show_title:
                self.ax.set_title(f'Protein Topology - Chain {chain}',
                                 fontsize=12, fontweight='bold', pad=8)

        self.fig.subplots_adjust(left=0.06, right=0.96, top=0.96, bottom=0.06)

    def _prepare_domain_colors(self, chain: str) -> None:
        """Assign color pairs to domains for this chain.

        Cycles through DOMAIN_COLOR_PAIRS for domains beyond the 5 defined pairs.
        Stores both helix and strand colors for each domain.
        """
        domains = self.protein.get_domains(chain)
        self.domain_colors = {}

        pairs = self.PENCIL_DOMAIN_COLOURS if self.style == 'pencil' else self.DOMAIN_COLOR_PAIRS
        for i, domain in enumerate(domains):
            helix_color, strand_color = pairs[i % len(pairs)]
            self.domain_colors[domain.name] = {
                'H': helix_color,
                'E': strand_color,
            }

    def _get_element_color(self, elem: dict, ss_type: str) -> str:
        """Get color for element, considering domain mapping.

        If show_domains is active and element overlaps a domain, use domain's
        color pair (helix or strand color based on ss_type).
        Otherwise use default secondary structure color.
        """
        if not self.domain_colors:
            return self.COLORS[ss_type]

        # Check if this element overlaps with any domain
        ss = elem['ss']
        domains = self.protein.get_domains(ss.chain)

        for domain in domains:
            # Check if secondary structure overlaps with any of the domain's ranges
            # (supports discontinuous domains with multiple ranges)
            overlaps = domain.contains_residue(ss.start) or domain.contains_residue(ss.end)
            if overlaps:
                domain_color_pair = self.domain_colors.get(domain.name)
                if domain_color_pair and isinstance(domain_color_pair, dict):
                    return domain_color_pair.get(ss_type, self.COLORS[ss_type])
                return self.COLORS[ss_type]

        return self.COLORS[ss_type]

    def _get_edge_color(self, elem: dict, ss_type: str) -> str:
        """Get edge color for element borders.

        For main domain (Domain A): use matching edge color
        For other domains (Domain B, C, etc.): use black border for better contrast
        """
        if not self.domain_colors:
            return self.EDGE_COLORS[ss_type]

        # Check which domain this element belongs to
        ss = elem['ss']
        domains = self.protein.get_domains(ss.chain)

        for i, domain in enumerate(domains):
            overlaps = domain.contains_residue(ss.start) or domain.contains_residue(ss.end)
            if overlaps:
                # Domain A (index 0) uses matching edge colors, others use black
                if i == 0:
                    return self.EDGE_COLORS[ss_type]
                else:
                    return '#000000'  # Black border for non-main domains

        return self.EDGE_COLORS[ss_type]

    def _draw_domain_boundaries(self, chain: str, domains: list) -> None:
        """Draw visual boxes around each domain group.

        Draws boxes and labels around SS elements that belong to each domain.
        """
        if not self.domain_grouping or not domains:
            return

        for domain_id, group_indices in self.domain_grouping.items():
            if not group_indices:
                continue

            # Convert sequence indices to spatial indices for element lookup
            # group_indices are sequence indices, self.elements is keyed by spatial indices
            spatial_indices = [self.seq_to_spatial.get(seq_idx) for seq_idx in group_indices]
            spatial_indices = [idx for idx in spatial_indices if idx is not None]

            # Get bounding box for this domain's elements
            domain_elements = [self.elements[i] for i in spatial_indices if i in self.elements]
            if not domain_elements:
                continue

            xs = [e['x'] for e in domain_elements]
            ys = [e['y'] for e in domain_elements]
            heights = [e['height'] * (1.2 if e['ss'].ss_type == 'H' else 1.3) for e in domain_elements]

            x_min = min(xs) - 1.5
            x_max = max(xs) + 1.5
            y_min = min(ys) - max(heights) - 1.0
            y_max = max(ys) + max(heights) + 1.0
            for e in domain_elements:
                if e.get('flat'):
                    y_min = min(y_min, e['flat_y'] - self.FLAT_THICKNESS / 2 - 1.0)
                    y_max = max(y_max, e['flat_y'] + self.FLAT_THICKNESS / 2 + 1.0)

            box_colour = '#000000'
            if self.style == 'pencil' and domain_id < len(domains):
                box_colour = self.domain_colors.get(domains[domain_id].name, {}).get('E', box_colour)

            # Draw subtle bounding box
            rect = mpatches.Rectangle(
                (x_min, y_min),
                x_max - x_min,
                y_max - y_min,
                facecolor='none',
                edgecolor=box_colour,
                linewidth=2,
                linestyle='--',
                alpha=0.4,
                zorder=0
            )
            self.ax.add_patch(rect)

            # Add domain label
            if domain_id < len(domains):
                domain_name = domains[domain_id].name
            else:
                domain_name = f"Domain {domain_id + 1}"

            self.ax.text(
                x_min + 0.5, y_max + 0.5,
                domain_name,
                fontsize=9, fontweight='bold',
                color=box_colour, alpha=0.6,
                zorder=5
            )

    @staticmethod
    def _name_colours(fill) -> dict:
        """Text colour and halo for an element name drawn on `fill`.

        The text is black or white, whichever has the higher WCAG contrast ratio
        against the fill; a thin halo in the other colour keeps the name readable
        where it is wider than its shape and spills onto the background.
        """
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(fill)]
        lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
        # contrast with black (lum + 0.05) / 0.05 vs with white 1.05 / (lum + 0.05)
        text, halo = ('black', 'white') if (lum + 0.05) ** 2 > 0.0525 else ('white', 'black')
        return dict(color=text, path_effects=[patheffects.withStroke(linewidth=2.2, foreground=halo)])

    def _draw_domain_legend(self, chain: str) -> None:
        """Domain legend below the plot, wrapped to the plot width.

        Anchored to the axes' bottom-left corner with offsets in points, so it
        never widens the figure the way a data-coordinate legend did.
        """
        import textwrap
        domains = self.protein.get_domains(chain)
        if not domains:
            return

        fontsize = 9
        line_pt = fontsize * 1.35
        axes_width_pt = self.fig.get_size_inches()[0] * self.ax.get_position().width * 72
        wrap_chars = max(40, int(axes_width_pt / (fontsize * 0.6)) - 6)
        text_x = 22

        def put(text, y_pt, x_pt=0, **kw):
            self.ax.annotate(text, xy=(0, 0), xycoords='axes fraction',
                             xytext=(x_pt, y_pt), textcoords='offset points',
                             ha='left', va='top', fontsize=fontsize,
                             annotation_clip=False, zorder=100, **kw)

        y = -8
        put("Domains:", y, fontweight='bold')
        y -= line_pt
        for domain in domains:
            if domain.is_discontinuous:
                label = f"{domain.name} ({domain.format_ranges()})"
            else:
                label = f"{domain.name} ({domain.start}-{domain.end})"
            wrapped = textwrap.fill(label, width=wrap_chars, subsequent_indent='    ')
            colors = self.domain_colors.get(domain.name, {'H': 'black', 'E': 'black'})
            if isinstance(colors, str):
                colors = {'H': colors, 'E': colors}
            put("\u25a0", y, 0, color=colors.get('H', 'black'))
            put("\u25a0", y, 10, color=colors.get('E', 'black'))
            put(wrapped, y, text_x, color='#222222')
            y -= line_pt * (wrapped.count("\n") + 1)


    def _get_matrix_output_path(self, output_file: str | Path) -> str | Path:
        """Generate output path for contact matrix by inserting '_matrix' before extension."""
        output_path = Path(output_file)
        stem = output_path.stem
        suffix = output_path.suffix
        parent = output_path.parent
        return parent / f"{stem}_matrix{suffix}"

    def _draw_contact_edges(self, ss_list: list[SecondaryStructure], chain_id: str, min_weight: float = 0.3) -> None:
        """Draw edges between contacting SSEs with alpha based on contact strength.

        Args:
            ss_list: List of secondary structure elements
            chain_id: Chain identifier
            min_weight: Minimum contact weight threshold to display (0.0-1.0)
        """
        # Compute contact weights if not already done
        contact_weights = self._compute_contact_weights(ss_list, chain_id)

        # Draw edges for each contact pair
        for i in self.ss_contacts:
            for j in self.ss_contacts[i]:
                if j > i:  # Draw each edge once
                    # Get contact weight
                    key = (i, j)
                    weight = contact_weights.get(key, 0.5)

                    # Filter weak contacts to reduce visual clutter
                    if weight < min_weight:
                        continue

                    # Get element positions
                    elem_i = self.elements.get(i)
                    elem_j = self.elements.get(j)
                    if not elem_i or not elem_j:
                        continue

                    pos_i = (elem_i['x'], elem_i['y'])
                    pos_j = (elem_j['x'], elem_j['y'])

                    # Draw line with alpha and width based on contact strength
                    alpha = 0.2 + 0.6 * weight  # 0.2 to 0.8 range
                    linewidth = 0.5 + 1.5 * weight  # 0.5 to 2.0 range

                    # Use curved edges for long-range contacts to avoid clutter
                    if abs(i - j) > 3:
                        self._draw_curved_edge(pos_i, pos_j, alpha, linewidth)
                    else:
                        # Short-range: draw straight line
                        self.ax.plot(
                            [pos_i[0], pos_j[0]],
                            [pos_i[1], pos_j[1]],
                            color='black',
                            alpha=alpha,
                            linewidth=linewidth,
                            zorder=0
                        )

    def _draw_curved_edge(self, pos_start: tuple, pos_end: tuple, alpha: float, linewidth: float) -> None:
        """Draw a curved edge using quadratic Bezier curve for visual clarity.

        Args:
            pos_start: Starting position (x, y)
            pos_end: Ending position (x, y)
            alpha: Line transparency
            linewidth: Line width
        """
        dx = pos_end[0] - pos_start[0]
        dy = pos_end[1] - pos_start[1]
        dist = np.sqrt(dx**2 + dy**2)

        if dist > 0:
            # Perpendicular offset for curve
            offset = min(dist * 0.2, 2.0)
            mid_x = (pos_start[0] + pos_end[0]) / 2
            mid_y = (pos_start[1] + pos_end[1]) / 2

            # Control point perpendicular to the line
            ctrl_x = mid_x - dy / dist * offset
            ctrl_y = mid_y + dx / dist * offset

            # Create Bezier curve path
            verts = [pos_start, (ctrl_x, ctrl_y), pos_end]
            codes = [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3]
            path = MPath(verts, codes)
            patch = mpatches.PathPatch(
                path,
                facecolor='none',
                edgecolor='black',
                linewidth=linewidth,
                alpha=alpha,
                zorder=0
            )
            self.ax.add_patch(patch)

    def _compute_contact_weights(self, ss_list: list[SecondaryStructure], chain_id: str) -> dict:
        """Compute contact weights based on distance using Gaussian kernel.

        Args:
            ss_list: List of secondary structure elements
            chain_id: Chain identifier

        Returns:
            Dictionary mapping (i, j) tuples to weights (0.0-1.0)
        """
        import math

        contact_weights = {}

        # Get all CA atoms for distance calculations
        try:
            chain = self.structure[0][chain_id]
        except (KeyError, IndexError, AttributeError):
            # Fallback: all contacts have equal weight
            for i in self.ss_contacts:
                for j in self.ss_contacts[i]:
                    if i < j:
                        contact_weights[(i, j)] = 0.7
            return contact_weights

        ca_atoms = []
        ca_to_res = {}
        for residue in chain:
            if residue.id[0] == ' ' and 'CA' in residue:
                ca = residue['CA']
                ca_atoms.append(ca)
                ca_to_res[ca] = residue.id[1]

        if not ca_atoms:
            # Fallback: all contacts have equal weight
            for i in self.ss_contacts:
                for j in self.ss_contacts[i]:
                    if i < j:
                        contact_weights[(i, j)] = 0.7
            return contact_weights

        # Build neighbor search
        from Bio.PDB import NeighborSearch
        ns = NeighborSearch(ca_atoms)

        # Map residues to SS elements
        res_to_ss = {}
        for i, ss in enumerate(ss_list):
            for res_num in range(ss.start, ss.end + 1):
                res_to_ss[res_num] = i

        # Compute weights for each contact
        contact_threshold = 10.0
        for atom in ca_atoms:
            res_num = ca_to_res[atom]
            if res_num not in res_to_ss:
                continue

            ss_i = res_to_ss[res_num]
            neighbors = ns.search(atom.coord, contact_threshold)

            for neighbor in neighbors:
                neighbor_res = ca_to_res.get(neighbor)
                if neighbor_res is None or neighbor_res not in res_to_ss:
                    continue

                ss_j = res_to_ss[neighbor_res]

                # Skip self-contacts only (allow sequential neighbors - they can be spatially close)
                if ss_i == ss_j:
                    continue

                # Calculate weight based on distance (Gaussian centered at 7.0 Å)
                distance = atom - neighbor
                weight = math.exp(-((distance - 7.0) / 3.0) ** 2)
                key = (min(ss_i, ss_j), max(ss_i, ss_j))
                contact_weights[key] = max(contact_weights.get(key, 0.0), weight)

        return contact_weights

    def _draw_contact_matrix(self, ss_list: list[SecondaryStructure], chain_id: str,
                           output_file: str | Path, dpi: int = 150) -> None:
        """Draw NxN contact matrix heatmap showing SSE-SSE contact strengths.

        Args:
            ss_list: List of secondary structure elements
            chain_id: Chain identifier
            output_file: Output file path for the heatmap
            dpi: DPI for PNG output
        """
        n = len(ss_list)
        if n == 0:
            return

        # Compute contact weights
        contact_weights = self._compute_contact_weights(ss_list, chain_id)

        # Build contact matrix
        matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i == j:
                    matrix[i, j] = 1.0  # Diagonal = self-contact
                else:
                    key = (min(i, j), max(i, j))
                    matrix[i, j] = contact_weights.get(key, 0.0)

        # Create figure for heatmap
        fig, ax = plt.subplots(figsize=(10, 10), dpi=100)

        # Create heatmap using imshow
        im = ax.imshow(matrix, cmap='Blues', aspect='auto', vmin=0, vmax=1)

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Contact Strength', rotation=270, labelpad=20, fontsize=10)

        # Generate labels based on element type and index (sequence order)
        helix_count = 1
        sheet_count = 1
        labels = []
        for ss in ss_list:
            if ss.ss_type == 'H':
                labels.append(f'α{helix_count}')
                helix_count += 1
            else:
                labels.append(f'β{sheet_count}')
                sheet_count += 1

        # Set tick labels
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=90, fontsize=9)
        ax.set_yticklabels(labels, fontsize=9)

        # Add grid for visual clarity
        ax.set_xticks(np.arange(n) - 0.5, minor=True)
        ax.set_yticks(np.arange(n) - 0.5, minor=True)
        ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5, alpha=0.3)

        # Labels and title
        ax.set_xlabel('Secondary Structure Element', fontsize=9, fontweight='bold')
        ax.set_ylabel('Secondary Structure Element', fontsize=9, fontweight='bold')
        ax.set_title('SSE Contact Matrix - Contact Strength Heatmap', fontsize=12, fontweight='bold', pad=20)

        # Save figure
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.close(fig)
