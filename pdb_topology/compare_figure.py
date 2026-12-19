"""Comparison figure: the two topology diagrams, one above the other.

Each structure is drawn with the normal topology renderer, so the figure reads
like the diagrams produced for a single structure. Elements that differ between
the two are outlined in the highlight colour: elements present in only one
structure, elements whose type changed, and strands whose pairing partners
differ.
"""
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .parser import ProteinStructure
from .visualizer import TopologyVisualizer

PAPER = '#F5F1EA'
INK = '#1C1A17'
HIGHLIGHT = '#B3412C'


def differing_elements(features_a, features_b, result):
    """(indices in A, indices in B) that differ: unmatched, retyped, or re-paired."""
    alignment = result['alignment']
    matched = {i: j for i, j in alignment if i is not None and j is not None}
    back = {j: i for i, j in matched.items()}

    odd_a = {i for i, j in alignment if i is not None and j is None}
    odd_b = {j for i, j in alignment if j is not None and i is None}
    for i, j in matched.items():
        if features_a['elements'][i]['type'] != features_b['elements'][j]['type']:
            odd_a.add(i)
            odd_b.add(j)

    pairs_a = {(p['i'], p['j']) for p in features_a['pairs']}
    pairs_b = {(p['i'], p['j']) for p in features_b['pairs']}
    for i, j in pairs_a:
        if (matched.get(i), matched.get(j)) not in pairs_b:
            odd_a.update((i, j))
    for i, j in pairs_b:
        if (back.get(i), back.get(j)) not in pairs_a:
            odd_b.update((i, j))
    return odd_a, odd_b


def _crop_to_content(image, tolerance=0.02):
    """Trim uniform background margins so the two diagrams sit close together."""
    rgb = image[:, :, :3]
    background = rgb[0, 0]
    ink = (np.abs(rgb - background).max(axis=2) > tolerance)
    rows = np.flatnonzero(ink.any(axis=1))
    cols = np.flatnonzero(ink.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return image
    pad = 8
    r0, r1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, image.shape[0])
    c0, c1 = max(cols[0] - pad, 0), min(cols[-1] + pad + 1, image.shape[1])
    return image[r0:r1, c0:c1]


def _render(features, highlight, path, style, dpi):
    protein = ProteinStructure(features['file'])
    viz = TopologyVisualizer(protein, style=style)
    viz.highlight_elements = set(highlight)
    viz.show_title = False  # the comparison figure labels each panel itself
    viz.create_diagram(str(path), chain=features['chain'], dpi=dpi)


def draw_comparison(name_a, features_a, name_b, features_b, result, output_path,
                    style='pencil', dpi=200):
    """Write a figure with structure A's diagram above structure B's."""
    odd_a, odd_b = differing_elements(features_a, features_b, result)

    with tempfile.TemporaryDirectory() as tmp:
        top_path = Path(tmp) / 'top.png'
        bottom_path = Path(tmp) / 'bottom.png'
        _render(features_a, odd_a, top_path, style, dpi)
        _render(features_b, odd_b, bottom_path, style, dpi)
        image_top = _crop_to_content(plt.imread(top_path))
        image_bottom = _crop_to_content(plt.imread(bottom_path))

    heights = [image_top.shape[0], image_bottom.shape[0]]
    scale = 11.0 / max(image_top.shape[1], image_bottom.shape[1])
    fig, axes = plt.subplots(2, 1, figsize=(11.0, sum(h * scale for h in heights) + 1.4),
                             gridspec_kw={'height_ratios': heights})
    fig.patch.set_facecolor(PAPER)

    for ax, image, name, odd in ((axes[0], image_top, name_a, odd_a),
                                 (axes[1], image_bottom, name_b, odd_b)):
        ax.imshow(image)
        ax.axis('off')
        label = f'{name}   ({len(odd)} element(s) differing)' if odd else name
        ax.set_title(label, fontsize=12, fontweight='bold', color=INK, loc='left', pad=6)

    differing = {k: v for k, v in sorted(result['properties'].items()) if v > 0}
    caption = ('identical in every property measured' if not differing else
               '   '.join(f'{k} {v:.2f}' for k, v in differing.items()))
    fig.text(0.5, 0.035, 'elements outlined in this colour differ between the two structures',
             ha='center', va='bottom', fontsize=9, color=HIGHLIGHT)
    fig.text(0.5, 0.012, caption, ha='center', va='bottom', fontsize=9, color=INK)

    fig.subplots_adjust(top=0.96, bottom=0.08, hspace=0.10)
    fig.savefig(output_path, dpi=dpi, facecolor=PAPER, bbox_inches='tight')
    plt.close(fig)
