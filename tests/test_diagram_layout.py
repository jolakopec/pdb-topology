"""The drawn diagram must show the topology, also when domains are drawn.

* strands of one sheet are drawn left-to-right in sheet order (or its mirror;
  any rotation for a closed barrel), as given by the DSSP sheet model
  (pdb_topology/sheets.py) - with and without domains
* domain boxes do not overlap
* elements and domain boxes lie inside the plotted area (nothing is cut off)
"""
import io
import contextlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mpatches
import pytest

from pdb_topology.cli import parse_manual_domains
from pdb_topology.parser import ProteinStructure
from pdb_topology.topology_features import extract_features
from pdb_topology.visualizer import TopologyVisualizer

BENCH = 'test_data/benchmark'
DOMAINS = {
    '1IGT': 'A:1-107,B:108-214',                       # antibody light chain, V and C
    '3PFK': 'A:1-138,B:139-253,A:254-320',             # one inserted domain
    '1PKN': ('A:12-41,B:42-107,C:108-117,D:118-216,'   # four domains, two insertions
             'C:217-327,B:328-387,A:388-530'),
}


def _draw(pdb, tmp_path, with_domains, style='modern'):
    with contextlib.redirect_stdout(io.StringIO()):
        protein = ProteinStructure(f'{BENCH}/{pdb}.pdb', detect_domains=False)
        chain = protein.get_chains()[0]
        if with_domains:
            protein.domains = parse_manual_domains(DOMAINS[pdb], chain)
        viz = TopologyVisualizer(protein, style=style)
        viz.create_diagram(tmp_path / f'{pdb}.png', chain=chain, show_domains=with_domains)
    return viz, chain


def _drawn_x(viz):
    """Sequence index of each element (among helices+strands) -> drawn x."""
    return {e['seq_idx']: e['x'] for e in viz.elements.values()}


def _is_sheet_order(drawn, order, closed):
    if drawn == order or drawn == order[::-1]:
        return True
    if closed:
        n = len(order)
        rotations = [order[k:] + order[:k] for k in range(n)]
        return any(drawn == r or drawn == r[::-1] for r in rotations)
    return False


CASES = [('3PFK', False), ('3PFK', True), ('1IGT', False), ('1IGT', True), ('1PKN', True)]


@pytest.mark.parametrize('pdb,with_domains', CASES)
def test_strands_are_drawn_in_sheet_order(pdb, with_domains, tmp_path):
    viz, chain = _draw(pdb, tmp_path, with_domains)
    features = extract_features(f'{BENCH}/{pdb}.pdb', chain=chain)
    x = _drawn_x(viz)
    for sheet in features['sheets']:
        if sheet['size'] < 3:
            continue
        drawn = sorted(sheet['order'], key=lambda i: x[i])
        assert _is_sheet_order(drawn, sheet['order'], sheet['closed']), (
            f"{pdb} domains={with_domains}: drawn {drawn}, sheet order {sheet['order']}")


def _domain_boxes(viz):
    return [p for p in viz.ax.patches
            if isinstance(p, mpatches.Rectangle) and p.get_linestyle() == '--']


@pytest.mark.parametrize('pdb', ['1IGT', '3PFK', '1PKN'])
def test_domain_boxes_do_not_overlap(pdb, tmp_path):
    viz, _ = _draw(pdb, tmp_path, True)
    boxes = [(b.get_x(), b.get_y(), b.get_x() + b.get_width(), b.get_y() + b.get_height())
             for b in _domain_boxes(viz)]
    assert len(boxes) >= 2
    for n, a in enumerate(boxes):
        for b in boxes[n + 1:]:
            overlap_x = min(a[2], b[2]) - max(a[0], b[0])
            overlap_y = min(a[3], b[3]) - max(a[1], b[1])
            assert overlap_x <= 0 or overlap_y <= 0, (pdb, a, b)


@pytest.mark.parametrize('pdb,with_domains', [('1PKN', True), ('3PFK', True), ('3PFK', False)])
def test_nothing_is_cut_off(pdb, with_domains, tmp_path):
    viz, _ = _draw(pdb, tmp_path, with_domains)
    x0, x1 = viz.ax.get_xlim()
    y0, y1 = viz.ax.get_ylim()
    for b in _domain_boxes(viz):
        assert x0 <= b.get_x() and b.get_x() + b.get_width() <= x1, (pdb, 'box x')
        assert y0 <= b.get_y() and b.get_y() + b.get_height() <= y1, (pdb, 'box y')
    for e in viz.elements.values():
        assert x0 <= e['x'] - e['width'] / 2 and e['x'] + e['width'] / 2 <= x1, (pdb, e['label'])
        assert y0 <= e['y'] - e['height'] / 2 and e['y'] + e['height'] / 2 <= y1, (pdb, e['label'])


@pytest.mark.parametrize('pdb,with_domains', CASES)
def test_strand_arrows_follow_sheet_directions(pdb, with_domains, tmp_path):
    """Within a sheet, two strands point the same way exactly when they are parallel."""
    viz, chain = _draw(pdb, tmp_path, with_domains)
    features = extract_features(f'{BENCH}/{pdb}.pdb', chain=chain)
    drawn = {e['seq_idx']: e['orientation'] for e in viz.elements.values()}
    direction = {int(k): v for k, v in features['strand_direction'].items()}
    for sheet in features['sheets']:
        signs = {drawn[i] * direction[i] for i in sheet['strands']}
        assert len(signs) == 1, (pdb, with_domains, {i: (drawn[i], direction[i]) for i in sheet['strands']})


# --- Domain placement (user's rules) -------------------------------------------
# Each further domain is drawn ABOVE the domain it is linked from, starting directly
# above the element the chain comes from; links join element ends on the same side.

def _by_label(pdb, chain):
    return {e['label']: e['index'] for e in extract_features(f'{BENCH}/{pdb}.pdb', chain=chain)['elements']}


def _by_seq(viz):
    return {e['seq_idx']: e for e in viz.elements.values()}


def test_following_domain_starts_directly_above_its_link(tmp_path):
    """1IGT: domain B (108-214) follows A; beta10 is drawn directly above beta9."""
    viz, chain = _draw('1IGT', tmp_path, True)
    lab, el = _by_label('1IGT', chain), _by_seq(viz)
    b9, b10 = el[lab['β9']], el[lab['β10']]
    assert b10['y'] > b9['y']
    assert abs(b10['x'] - b9['x']) < 0.5, (b9['x'], b10['x'])
    top_of_a = max(e['y'] for i, e in el.items() if i <= lab['β9'])
    assert all(e['y'] > top_of_a for i, e in el.items() if i >= lab['β10'])


def test_inserted_domain_is_drawn_above_its_host(tmp_path):
    """3PFK: domain B (139-253) is inserted into A; it starts directly above beta5."""
    viz, chain = _draw('3PFK', tmp_path, True)
    lab, el = _by_label('3PFK', chain), _by_seq(viz)
    b5, a5 = el[lab['β5']], el[lab['α5']]
    assert a5['y'] > b5['y']
    assert abs(a5['x'] - b5['x']) < 0.5, (b5['x'], a5['x'])
    in_b = {i for i, e in el.items() if 139 <= e['ss'].start <= 253}
    top_of_a = max(e['y'] for i, e in el.items() if i not in in_b)
    assert all(el[i]['y'] > top_of_a for i in in_b)


# --- Link ends ------------------------------------------------------------------
# A link inside a row always joins top to top or bottom to bottom. Where the DSSP
# sheet directions make that impossible with upright elements (1IGT beta10 and
# beta11 are antiparallel with only alpha1 between), a helix in that stretch is
# drawn lying flat ('flat': True) along the top ('side': +1) or bottom (-1) of the
# row, so both its links join on that side. The one exception is a crossover:
# two consecutive strands DSSP pairs as parallel (1PKN beta4 -> beta5) - the link
# must go from one end to the other and is drawn as a diagonal, as before.

def _ends(e):
    """(entry side, exit side) of a drawn element, +1 top / -1 bottom."""
    if e.get('flat'):
        return e['side'], e['side']
    return -e['orientation'], e['orientation']


def _parallel_pairs(viz, chain):
    from pdb_topology.sheets import compute_sheets
    ss = [s for s in viz.protein.get_secondary_structures(chain) if s.ss_type in ('H', 'E')]
    model = compute_sheets(viz.protein.structure, chain, ss, dssp=viz.protein.dssp_classic())
    return {(p.i, p.j) for p in model.pairs if p.orientation == 'parallel'}


@pytest.mark.parametrize('pdb,with_domains', CASES + [('1PKN', False)])
def test_links_in_a_row_join_top_to_top_or_bottom_to_bottom(pdb, with_domains, tmp_path):
    viz, chain = _draw(pdb, tmp_path, with_domains)
    el, parallel = _by_seq(viz), _parallel_pairs(viz, chain)
    bad = []
    for i in range(len(el) - 1):
        a, b = el[i], el[i + 1]
        if a['y'] != b['y'] or (i, i + 1) in parallel:
            continue
        if _ends(a)[1] != _ends(b)[0]:
            bad.append(f"{a['label']}->{b['label']}")
    assert not bad, f"{pdb} domains={with_domains}: links from one end to the other: {bad}"


def test_helix_between_antiparallel_strands_lies_flat(tmp_path):
    """1IGT: beta10 and beta11 are antiparallel with only alpha1 between; beta14 ->
    alpha2 -> beta15 cannot all join on the same side with alpha2 upright either."""
    viz, chain = _draw('1IGT', tmp_path, True)
    flat = sorted(e['label'] for e in viz.elements.values() if e.get('flat'))
    assert flat == ['α1', 'α2'], flat
    lab, el = _by_label('1IGT', chain), _by_seq(viz)
    a1 = el[lab['α1']]
    assert _ends(el[lab['β10']])[1] == a1['side'] == _ends(el[lab['β11']])[0]


# Fewest flat helices that make every link in a row join the same ends (exhaustive
# over sheet signs, dynamic programming over the chain; crossovers exempt),
# computed once for these structures.
FEWEST_FLAT = {('3PFK', False): 2, ('3PFK', True): 2, ('1IGT', False): 2, ('1IGT', True): 2,
               ('1PKN', True): 2, ('1PKN', False): 3, ('1MBN', False): 0}


@pytest.mark.parametrize('pdb,with_domains', sorted(FEWEST_FLAT))
def test_no_more_helices_lie_flat_than_needed(pdb, with_domains, tmp_path):
    viz, _ = _draw(pdb, tmp_path, with_domains)
    flat = [e['label'] for e in viz.elements.values() if e.get('flat')]
    assert len(flat) == FEWEST_FLAT[pdb, with_domains], flat


@pytest.mark.parametrize('pdb,with_domains', CASES + [('1PKN', False), ('1MBN', False)])
def test_helices_lie_flat_only_between_elements_of_their_row(pdb, with_domains, tmp_path):
    """A flat helix is only needed between two elements of its own row; an all-helix
    protein (myoglobin) has no sheet directions to satisfy, so nothing lies flat."""
    viz, _ = _draw(pdb, tmp_path, with_domains)
    el = _by_seq(viz)
    for i, e in el.items():
        if e.get('flat'):
            assert e['ss'].ss_type == 'H', (pdb, e['label'])
            assert 0 < i < len(el) - 1, (pdb, e['label'])
            assert el[i - 1]['y'] == e['y'] == el[i + 1]['y'], (pdb, e['label'])
    if pdb == '1MBN':
        assert not any(e.get('flat') for e in el.values())


def test_link_between_rows_joins_the_facing_ends(tmp_path):
    """1IGT beta9 -> beta10 (user: 'exactly what I want'): up out of beta9's top,
    straight into beta10's bottom in the row above."""
    viz, chain = _draw('1IGT', tmp_path, True)
    lab, el = _by_label('1IGT', chain), _by_seq(viz)
    assert _ends(el[lab['β9']])[1] == 1
    assert _ends(el[lab['β10']])[0] == -1


def _saturated_hues(viz):
    import colorsys
    from matplotlib.colors import to_rgba_array
    hues = set()
    for artist in viz.ax.get_children():
        colours = []
        for getter in ('get_color', 'get_edgecolor', 'get_facecolor'):
            try:
                colours.extend(to_rgba_array(getattr(artist, getter)()))
            except Exception:
                pass
        for r, g, b, a in colours:
            h, l, sat = colorsys.rgb_to_hls(r, g, b)
            if a > 0 and sat > 0.3 and 0.15 < l < 0.9:
                hues.add(round(h * 36))  # 10-degree bins
    return hues


def test_pencil_domains_are_drawn_in_their_own_colours(tmp_path):
    viz, _ = _draw('3PFK', tmp_path, True, style='pencil')
    assert len(_saturated_hues(viz)) >= 2


def test_pencil_loops_take_their_domain_colour_links_between_domains_are_black(tmp_path, monkeypatch):
    """1IGT pencil: loops inside a domain are drawn in that domain's outline colour;
    the link from domain A to domain B is black."""
    from matplotlib.colors import to_rgb
    import pdb_topology.visualizer as visualizer
    calls = []
    real = visualizer.draw_pencil_loop

    def record(*args, **kwargs):
        calls.append(kwargs.get('color'))
        return real(*args, **kwargs)

    monkeypatch.setattr(visualizer, 'draw_pencil_loop', record)
    viz, chain = _draw('1IGT', tmp_path, True, style='pencil')
    el = _by_seq(viz)
    assert len(calls) == len(el) - 1, 'one pencil stroke per link, in sequence order'
    for i, colour in enumerate(calls):
        a, b = el[i], el[i + 1]
        da, db = viz.ss_to_domain[i], viz.ss_to_domain[i + 1]
        if da == db:
            name = viz.protein.get_domains(chain)[da].name
            own = {to_rgb(c) for c in viz.domain_colors[name].values()}
            assert colour is not None and to_rgb(colour) in own, (a['label'], b['label'], colour)
        else:
            assert colour is not None and to_rgb(colour) == (0.0, 0.0, 0.0), (a['label'], b['label'], colour)


def test_pencil_without_domains_keeps_graphite_loops(tmp_path, monkeypatch):
    import pdb_topology.visualizer as visualizer
    from pdb_topology.pencil_elements import INK
    calls = []
    real = visualizer.draw_pencil_loop
    monkeypatch.setattr(visualizer, 'draw_pencil_loop',
                        lambda *a, **k: (calls.append(k.get('color', INK)), real(*a, **k)))
    _draw('3PFK', tmp_path, False, style='pencil')
    assert calls and all(c in (None, INK) for c in calls)


# --- Mirrored domains -----------------------------------------------------------
# A domain row may be drawn mirrored left-to-right (its sheets stay in sheet order,
# mirrored) so that the links between domains cross as little as possible.
# 3PFK: beta5 -> alpha5 and beta9 -> alpha9 crossed; with domain B mirrored both
# are straight parallel verticals.

def _domain_link_paths(pdb, tmp_path, monkeypatch):
    """Paths of the black (between-domain) pencil links, in sequence order."""
    from matplotlib.colors import to_rgb
    import numpy as np
    import pdb_topology.visualizer as visualizer
    paths = []
    real = visualizer.draw_pencil_loop

    def record(ax, xs, ys, **kwargs):
        if kwargs.get('color') is not None and to_rgb(kwargs['color']) == (0.0, 0.0, 0.0):
            paths.append(list(zip(np.asarray(xs, float), np.asarray(ys, float))))
        return real(ax, xs, ys, **kwargs)

    monkeypatch.setattr(visualizer, 'draw_pencil_loop', record)
    viz, chain = _draw(pdb, tmp_path, True, style='pencil')
    return paths, viz, chain


def _crossing_pairs(paths):
    def side(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def cross(p, q, r, s):
        return side(p, q, r) * side(p, q, s) < 0 and side(r, s, p) * side(r, s, q) < 0

    return sum(any(cross(P[i], P[i + 1], Q[j], Q[j + 1])
                   for i in range(len(P) - 1) for j in range(len(Q) - 1))
               for k, P in enumerate(paths) for Q in paths[k + 1:])


def test_mirrored_domain_keeps_links_between_domains_parallel(tmp_path, monkeypatch):
    paths, viz, chain = _domain_link_paths('3PFK', tmp_path, monkeypatch)
    assert len(paths) == 2
    assert _crossing_pairs(paths) == 0
    for path in paths:  # straight up or down: one x along the whole link
        xs = [x for x, _ in path]
        assert max(xs) - min(xs) < 0.05, (min(xs), max(xs))
    lab, el = _by_label('3PFK', chain), _by_seq(viz)
    assert abs(el[lab['α5']]['x'] - el[lab['β5']]['x']) < 0.5
    assert abs(el[lab['β9']]['x'] - el[lab['α9']]['x']) < 0.5


def test_links_between_domains_cross_less_in_1PKN(tmp_path, monkeypatch):
    """1PKN: 3 crossing pairs of domain links before mirroring (2026-10-20)."""
    paths, _, _ = _domain_link_paths('1PKN', tmp_path, monkeypatch)
    assert len(paths) == 6
    assert _crossing_pairs(paths) < 3


# --- Label contrast -------------------------------------------------------------
# Element names must be readable: WCAG AA contrast (>= 4.5:1) between the text and the
# shape it sits on, and a name wider than its shape (1IGT beta10, a 2-residue strand)
# needs a halo that contrasts with the text, because it spills onto the background.

def _luminance(colour):
    from matplotlib.colors import to_rgb
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(colour)]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast(a, b):
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _halo(text):
    """Colour of a stroke drawn around the text, or None."""
    from matplotlib import patheffects
    for effect in text.get_path_effects():
        if isinstance(effect, patheffects.withStroke):
            return effect._gc.get('foreground')
    return None


@pytest.mark.parametrize('pdb,with_domains,style', [
    ('1IGT', True, 'modern'), ('1IGT', False, 'modern'), ('3PFK', True, 'modern'),
    ('1IGT', True, 'classic'), ('3PFK', False, 'classic')])
def test_element_names_are_readable(pdb, with_domains, style, tmp_path):
    viz, _ = _draw(pdb, tmp_path, with_domains, style=style)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    renderer = FigureCanvasAgg(viz.fig).get_renderer()
    names = {e['label'] for e in viz.elements.values()}
    shapes = [p for p in viz.ax.patches if p.get_zorder() < 12 and p.get_facecolor()[3] == 1.0]
    checked, bad = 0, []
    for text in viz.ax.texts:
        if text.get_text() not in names:
            continue
        box = text.get_window_extent(renderer)
        cx, cy = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
        under = [p for p in shapes if p.contains_point((cx, cy))]
        assert under, text.get_text()
        shape = max(under, key=lambda p: p.get_zorder())
        fill = shape.get_facecolor()
        checked += 1
        if _contrast(text.get_color(), fill[:3]) < 4.5:
            bad.append(f"{text.get_text()}: contrast {_contrast(text.get_color(), fill[:3]):.1f} on its shape")
        if not (shape.contains_point((box.x0, cy)) and shape.contains_point((box.x1, cy))):
            halo = _halo(text)
            if halo is None or _contrast(text.get_color(), halo) < 4.5:
                bad.append(f"{text.get_text()}: wider than its shape, no contrasting halo")
    assert checked == len(names)
    assert not bad, bad
