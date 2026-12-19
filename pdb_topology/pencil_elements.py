#!/usr/bin/env python3
"""
Pencil-style topology element templates: cylinder (helix) and arrow (strand).

Shading is built from actual hatching strokes whose density encodes tone,
the same way a real pencil drawing works — not via image filters.

Run:
    docker compose run --rm pdb-topology -c "python pdb_topology/pencil_elements.py"
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Polygon

PAPER = '#F5F1EA'   # warm cream paper
INK   = '#1C1A17'   # near-black graphite


# ─── low-level helpers ────────────────────────────────────────────────────────

def _smooth_noise(n: int, sigma: float, rng) -> np.ndarray:
    raw = rng.normal(0, 1, n)
    k = max(1, int(sigma))
    smooth = np.convolve(raw, np.ones(k) / k, mode='same')
    smooth[0] = smooth[-1] = 0.0
    return smooth


def wobbly_curve(xs, ys, jitter: float = 0.005, rng=None):
    """Perturb a polyline perpendicularly with smooth noise.  jitter ∝ path length."""
    rng = rng or np.random.default_rng(42)
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    n = len(xs)
    if n < 2:
        return xs.copy(), ys.copy()
    length = float(np.hypot(np.diff(xs), np.diff(ys)).sum()) or 1.0
    tx, ty = np.gradient(xs), np.gradient(ys)
    norms = np.hypot(tx, ty) + 1e-10
    px, py = -ty / norms, tx / norms
    noise = _smooth_noise(n, sigma=n / 4.0, rng=rng) * jitter * length
    return xs + px * noise, ys + py * noise


def draw_4b_outline(ax, xs, ys, jitter=0.006, linewidth=1.3, alpha=0.72,
                    zorder=8, rng=None, color=None, **plot_kw):
    """Soft pencil outline: thin wobbly core + barely-there fringe.

    Two layers only — fringe is very narrow so it reads as soft graphite
    texture, not an eraser smudge.
    """
    rng = rng or np.random.default_rng(42)
    kw = dict(color=color or INK, solid_capstyle='round', zorder=zorder, **plot_kw)

    xw_fringe, yw_fringe = wobbly_curve(xs, ys, jitter=jitter * 0.7, rng=rng)
    xw_core,   yw_core   = wobbly_curve(xs, ys, jitter=jitter * 1.2, rng=rng)

    ax.plot(xw_fringe, yw_fringe, linewidth=linewidth * 1.9, alpha=alpha * 0.05, **kw)
    ax.plot(xw_core,   yw_core,   linewidth=linewidth,        alpha=alpha,        **kw)


def draw_pencil_loop(ax, xs, ys, linewidth=1.0, alpha=0.75, zorder=1,
                     caps=(), rng=None, color=INK):
    """Confident connector stroke: smooth path with a tiny fixed-size drift.

    Unlike draw_4b_outline, the wobble amplitude does not grow with path
    length, so long loops stay as steady as short ones.  `caps` is a list of
    (cx, cy, rx, ry) helix-top ellipses; the stroke is redrawn on top of each
    cap so it visibly reaches the cap centre instead of vanishing behind it.
    """
    rng = rng or np.random.default_rng(42)
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    # Resample densely so the polyline never shows kinks
    t_old = np.linspace(0, 1, len(xs))
    t_new = np.linspace(0, 1, 240)
    xs, ys = np.interp(t_new, t_old, xs), np.interp(t_new, t_old, ys)
    length = float(np.hypot(np.diff(xs), np.diff(ys)).sum()) or 1.0
    xw, yw = wobbly_curve(xs, ys, jitter=0.04 / length, rng=rng)

    kw = dict(color=color, linewidth=linewidth, alpha=alpha,
              solid_capstyle='round')
    ax.plot(xw, yw, zorder=zorder, **kw)
    for cx, cy, rx, ry in caps:
        clip = Ellipse((cx, cy), 2 * rx, 2 * ry, facecolor='none',
                       edgecolor='none', transform=ax.transData)
        ax.add_patch(clip)
        top, = ax.plot(xw, yw, zorder=8.5, **kw)
        top.set_clip_path(clip)


def _clip_to_patch(lines, patch):
    for ln in lines:
        ln.set_clip_path(patch)
        ln.set_clip_on(True)


def _densify_polygon(pts, n_per_segment=6):
    """Insert evenly-spaced points along each polygon edge for smooth wobble."""
    out = []
    n = len(pts)
    for i in range(n):
        p0, p1 = np.array(pts[i]), np.array(pts[(i + 1) % n])
        for k in range(n_per_segment):
            out.append(tuple(p0 + (k / n_per_segment) * (p1 - p0)))
    return out


def _expand_polygon(pts, margin):
    """Push each vertex outward from the polygon centroid by margin."""
    cx_p = sum(p[0] for p in pts) / len(pts)
    cy_p = sum(p[1] for p in pts) / len(pts)
    out = []
    for x, y in pts:
        dx, dy = x - cx_p, y - cy_p
        d = np.hypot(dx, dy)
        f = (d + margin) / d if d > 1e-10 else 1.0
        out.append((cx_p + dx * f, cy_p + dy * f))
    return out


# ─── shade functions ──────────────────────────────────────────────────────────

def _cylinder_body_shade(t: float) -> float:
    """t in [0,1] left→right.  Light from upper-left: highlight at ~28%."""
    h = 0.28
    if t < h:
        return 0.55 * (1.0 - t / h) ** 1.2        # left secondary shadow
    return ((t - h) / (1.0 - h)) ** 1.05           # highlight → deep right shadow


def _bottom_cap_shade(nx: float, ny: float) -> float:
    """Shade for the bottom face: mostly in shadow, slight rim highlight at front."""
    dist_from_front = (ny + 1.0) / 2.0        # 0 = front rim, 1 = back rim
    rim = np.sqrt(nx ** 2 + ny ** 2)
    return float(np.clip(0.35 + dist_from_front * 0.45 + rim ** 2 * 0.20, 0.0, 1.0))


def _arrow_shade(t: float) -> float:
    """Flat ribbon bevel: highlight left-of-centre, shadow right."""
    h = 0.25
    if t < h:
        return 0.40 * (1.0 - t / h)
    return 0.80 * ((t - h) / (1.0 - h)) ** 0.80


# ─── hatching engine ──────────────────────────────────────────────────────────

def _hatch_strokes(
    x0, x1, y0, y1,
    shade_fn,                        # shade_fn(t) → [0,1] by x-position
    angle_deg=82.0,
    n_strokes=400,
    stroke_len_range=(0.12, 0.32),   # fraction of (y1-y0)
    passes=2,
    alpha_base=0.65,
    linewidth_range=(0.40, 1.05),
    smear=True,
    color=None,
    rng=None,
):
    """Return unclipped Line2D objects using short random strokes."""
    ink = color or INK
    rng = rng or np.random.default_rng(42)
    W, H = x1 - x0, y1 - y0
    pass_angles  = [angle_deg, angle_deg + 38.0, angle_deg - 24.0, angle_deg + 62.0]
    pass_a_scale = [1.00,      0.72,              0.52,              0.38]
    out = []

    for p in range(passes):
        a0 = np.deg2rad(pass_angles[p % len(pass_angles)])

        # Sample x positions biased by shade
        n_cand = n_strokes * 5
        xs = rng.uniform(x0, x1, n_cand)
        ts = (xs - x0) / max(W, 1e-10)
        sh = np.fromiter((shade_fn(float(t)) for t in ts), float, n_cand)
        keep = rng.random(n_cand) < sh
        xs_k, sh_k = xs[keep][:n_strokes], sh[keep][:n_strokes]

        for xi, shade in zip(xs_k, sh_k):
            if shade < 0.04:
                continue
            yi   = rng.uniform(y0, y1)
            frac = rng.uniform(*stroke_len_range) * (1.0 - 0.2 * shade)
            sl   = frac * H
            a    = a0 + np.deg2rad(rng.normal(0, 4.5))
            ca, sa = np.cos(a), np.sin(a)
            alpha = alpha_base * shade * rng.uniform(0.60, 1.0) * pass_a_scale[p % len(pass_a_scale)]
            lw    = rng.uniform(*linewidth_range) * (0.45 + 0.55 * shade)

            x0s = xi - ca * sl / 2;  x1s = xi + ca * sl / 2
            y0s = yi - sa * sl / 2;  y1s = yi + sa * sl / 2

            # Smear bloom: wide, near-transparent copy simulating graphite drag.
            # Only in darker areas (shade > 0.2) where smearing is visible.
            # Disable for small-scale renders where smear dominates element width.
            if smear and shade > 0.20 and p == 0:
                smear_lw = lw * rng.uniform(4.5, 9.0)
                smear_alpha = alpha * rng.uniform(0.10, 0.22)
                # Slight random perpendicular drift for the smear
                drift = rng.normal(0, lw * 0.8)
                px_n, py_n = -sa, ca          # perpendicular to stroke
                out.append(Line2D(
                    [x0s + px_n * drift, x1s + px_n * drift],
                    [y0s + py_n * drift, y1s + py_n * drift],
                    color=ink, alpha=float(smear_alpha), linewidth=float(smear_lw),
                    solid_capstyle='round',
                ))

            out.append(Line2D(
                [x0s, x1s], [y0s, y1s],
                color=ink, alpha=float(alpha), linewidth=float(lw),
                solid_capstyle='round',
            ))
    return out


def _cap_strokes_2d(ax, cx, cy, rx, ry, cap_patch, n_strokes=220, hatch_alpha=1.0,
                    color=None, rng=None):
    """Shade the elliptical cap with 2-D position-aware strokes.

    Highlight at front-centre-left; shadow deepens at the far rim and right edge.
    Strokes run at a shallow angle so they read as lying on a horizontal surface.
    """
    rng = rng or np.random.default_rng(42)
    # Rejection-sample random points inside the ellipse
    n_try = n_strokes * 8
    px = rng.uniform(cx - rx, cx + rx, n_try)
    py = rng.uniform(cy - ry, cy + ry, n_try)
    inside = ((px - cx) / rx) ** 2 + ((py - cy) / ry) ** 2 <= 1.0
    px, py = px[inside][:n_strokes], py[inside][:n_strokes]

    lines = []
    for xi, yi in zip(px, py):
        nx = (xi - cx) / rx   # -1 (left) … +1 (right)
        ny = (yi - cy) / ry   # -1 (front) … +1 (back)

        # 2-D shade: brighter toward front-left centre
        hl_nx, hl_ny = -0.18, -0.22
        dist = np.sqrt((nx - hl_nx) ** 2 * 0.75 + (ny - hl_ny) ** 2)
        rim  = np.sqrt(nx ** 2 + ny ** 2)              # 0 = centre, ≈1 = edge
        shade = np.clip(dist * 0.72 + rim ** 3 * 0.28, 0.0, 1.0) ** 0.90

        if shade < 0.06 or rng.random() > shade * 1.2:
            continue

        # Strokes angled ~30-40° — they read as lying flat on the top surface
        angle = np.deg2rad(rng.uniform(22, 45) + rng.normal(0, 6))
        ca, sa = np.cos(angle), np.sin(angle)
        sl  = rx * rng.uniform(0.22, 0.55)
        alpha = 0.78 * hatch_alpha * shade * rng.uniform(0.55, 1.0)
        lw    = rng.uniform(0.50, 1.10) * (0.45 + 0.55 * shade)

        ln = Line2D(
            [xi - ca * sl / 2, xi + ca * sl / 2],
            [yi - sa * sl / 2, yi + sa * sl / 2],
            color=color or INK, alpha=float(alpha), linewidth=float(lw),
            solid_capstyle='round', zorder=5,
        )
        ax.add_line(ln)
        lines.append(ln)

    _clip_to_patch(lines, cap_patch)


# ─── element drawers ──────────────────────────────────────────────────────────

def draw_pencil_cylinder(ax, cx=0.0, cy=0.0, width=1.0, height=3.0,
                         jitter=0.006, show_bottom=False, angle_offset=0.0,
                         smear=True, hatch_alpha=1.0, outline_scale=1.0, color=None,
                         hatch_color=None, rng=None):
    """Draw a pencil-shaded 3-D cylinder centred at (cx, cy)."""
    rng = rng or np.random.default_rng(42)

    rx      = width / 2
    ry_cap  = width * 0.18
    yt      = cy + height / 2
    yb      = cy - height / 2

    # ── clip body polygon (top half-ellipse + sides + bottom half-ellipse) ────
    th_top = np.linspace(0,    np.pi, 40)
    th_bot = np.linspace(np.pi, 2 * np.pi, 40)
    xe_top = cx + rx * np.cos(th_top);  ye_top = yt + ry_cap * np.sin(th_top)
    xe_bot = cx + rx * np.cos(th_bot);  ye_bot = yb + ry_cap * np.sin(th_bot)
    body_patch = Polygon(
        list(zip(xe_top, ye_top)) + list(zip(xe_bot, ye_bot)),
        closed=True, facecolor=PAPER, edgecolor='none', zorder=2,
    )
    ax.add_patch(body_patch)

    # ── body hatching ──────────────────────────────────────────────────────────
    body_lines = _hatch_strokes(
        cx - rx, cx + rx, yb - ry_cap, yt + ry_cap,
        shade_fn=_cylinder_body_shade,
        angle_deg=83.0 + angle_offset,
        n_strokes=max(80, round(62 * width * height)),
        stroke_len_range=(0.10, 0.26),
        passes=2,
        alpha_base=0.48 * hatch_alpha,
        linewidth_range=(0.35, 0.85),
        smear=smear,
        color=hatch_color,
        rng=rng,
    )
    for ln in body_lines:
        ax.add_line(ln)
    _clip_to_patch(body_lines, body_patch)

    # ── top cap: solid fill + 2-D shading ─────────────────────────────────────
    # Fill so the cap covers the body hatching behind it
    cap_fill = Ellipse((cx, yt), width, ry_cap * 2,
                       facecolor=PAPER, edgecolor='none', alpha=1.0, zorder=4)
    ax.add_patch(cap_fill)

    # Clip patch (invisible, used for stroke clipping)
    cap_clip = Ellipse((cx, yt), width, ry_cap * 2,
                       facecolor='none', edgecolor='none', zorder=4)
    ax.add_patch(cap_clip)

    # 2-D shading strokes on the cap surface
    _cap_strokes_2d(ax, cx, yt, rx, ry_cap, cap_clip, n_strokes=220, hatch_alpha=hatch_alpha,
                    color=hatch_color, rng=rng)

    # ── outlines — 2B soft graphite ───────────────────────────────────────────
    n = 42
    yl = np.linspace(yb, yt, n)

    # Left edge
    draw_4b_outline(ax, np.full(n, cx - rx), yl, jitter=jitter, rng=rng, color=color,
                    linewidth=1.9 * outline_scale, alpha=0.88, zorder=8)
    # Right edge
    draw_4b_outline(ax, np.full(n, cx + rx), yl, jitter=jitter, rng=rng, color=color,
                    linewidth=1.9 * outline_scale, alpha=0.88, zorder=8)

    # Top ellipse outline
    th = np.linspace(0, 2 * np.pi, 64)
    draw_4b_outline(ax, cx + rx * np.cos(th), yt + ry_cap * np.sin(th),
                    jitter=jitter * 0.55, linewidth=1.9 * outline_scale, alpha=0.88,
                    zorder=9, rng=rng, color=color)

    # Back arc (upper half of bottom ellipse): was dashed hidden-line, now a faint hint
    th_back = np.linspace(0, np.pi, 40)
    xb_arc = cx + rx * np.cos(th_back)
    yb_arc = yb + ry_cap * np.sin(th_back)
    xb_w, yb_w = wobbly_curve(xb_arc, yb_arc, jitter=jitter * 0.4, rng=rng)
    ax.plot(xb_w, yb_w, color=INK, linewidth=0.7 * outline_scale, alpha=0.20, zorder=8)

    if show_bottom:
        # Front arc (lower half of bottom ellipse): the visible bottom rim.
        # Same viewpoint as the regular cylinder — just the bottom edge is now
        # a solid outline instead of being implied.  No interior fill needed;
        # the body hatching already reaches down to this arc naturally.
        th_front = np.linspace(np.pi, 2 * np.pi, 48)
        xf = cx + rx * np.cos(th_front)
        yf = yb + ry_cap * np.sin(th_front)
        draw_4b_outline(ax, xf, yf, jitter=jitter * 0.55,
                        linewidth=1.8 * outline_scale, alpha=0.85, zorder=9, rng=rng, color=color)


def draw_pencil_arrow(ax, cx=0.0, cy=0.0, width=1.0, height=3.0,
                      direction=1, jitter=0.006, angle_offset=0.0,
                      smear=True, hatch_alpha=1.0, outline_scale=1.0, color=None,
                      hatch_color=None, rng=None):
    """Draw a pencil-shaded 2-D arrow (β-strand) centred at (cx, cy)."""
    rng = rng or np.random.default_rng(42)

    bw = width * 0.58
    hw = width
    hh = height * 0.25
    yt, yb = cy + height / 2, cy - height / 2

    if direction == 1:
        pts = [(cx - bw/2, yb), (cx - bw/2, yt - hh),
               (cx - hw/2, yt - hh), (cx, yt),
               (cx + hw/2, yt - hh), (cx + bw/2, yt - hh),
               (cx + bw/2, yb)]
    else:
        pts = [(cx - bw/2, yt), (cx - bw/2, yb + hh),
               (cx - hw/2, yb + hh), (cx, yb),
               (cx + hw/2, yb + hh), (cx + bw/2, yb + hh),
               (cx + bw/2, yt)]

    # Paper fill: exact polygon prevents strokes showing through gaps
    ax.add_patch(Polygon(pts, closed=True,
                         facecolor=PAPER, edgecolor='none', zorder=2))

    # ── Pre-compute one wobbly path per edge ──────────────────────────────────
    # Outline and clip share these same paths: hatching is bounded by the line
    # that's actually drawn, not by a clean geometric polygon.
    n_sides = len(pts)
    edge_paths = []
    for i in range(n_sides):
        p0, p1 = pts[i], pts[(i + 1) % n_sides]
        edge_len = np.hypot(p1[0] - p0[0], p1[1] - p0[1])
        n_pts = max(8, int(edge_len / (width * 0.06)))
        t = np.linspace(0, 1, n_pts)
        ex = p0[0] + t * (p1[0] - p0[0])
        ey = p0[1] + t * (p1[1] - p0[1])
        xw, yw = wobbly_curve(ex, ey, jitter=jitter, rng=rng)
        edge_paths.append((xw, yw))

    # Clip polygon built from the same wobbly edge paths
    clip_pts = []
    for xw, yw in edge_paths:
        clip_pts.extend(zip(xw, yw))
    clip_patch = Polygon(clip_pts, closed=True,
                         facecolor='none', edgecolor='none', zorder=2)
    ax.add_patch(clip_patch)

    # ── Hatching — density scaled to element area ─────────────────────────────
    xs_p = [p[0] for p in pts]; ys_p = [p[1] for p in pts]
    n_strokes = max(120, round(110 * width * height))
    lines = _hatch_strokes(
        min(xs_p), max(xs_p), min(ys_p), max(ys_p),
        shade_fn=_arrow_shade,
        angle_deg=76.0 + angle_offset,
        n_strokes=n_strokes,
        stroke_len_range=(0.09, 0.24),
        passes=2,
        alpha_base=0.72 * hatch_alpha,
        linewidth_range=(0.45, 1.05),
        smear=smear,
        color=hatch_color,
        rng=rng,
    )
    for ln in lines:
        ax.add_line(ln)
    _clip_to_patch(lines, clip_patch)

    # ── Outline: draw the pre-computed wobbly paths with soft stroke ──────────
    # Near-zero jitter here because the wobble is already baked into edge_paths
    for xw, yw in edge_paths:
        draw_4b_outline(ax, xw, yw, jitter=0.001, linewidth=1.8 * outline_scale, alpha=0.86,
                        zorder=8, rng=rng, color=color)


# ─── topology row ─────────────────────────────────────────────────────────────

def _bezier_pts(x0, y0, cx, cy, x1, y1, n=40):
    """Quadratic Bezier from (x0,y0) through control (cx,cy) to (x1,y1)."""
    t = np.linspace(0, 1, n)
    bx = (1-t)**2 * x0 + 2*(1-t)*t * cx + t**2 * x1
    by = (1-t)**2 * y0 + 2*(1-t)*t * cy + t**2 * y1
    return bx, by


def _draw_loop_connector(ax, x0, y0, x1, y1, yt, yb, jitter=0.005, rng=None):
    """Pencil bezier loop between two element connection points."""
    rng = rng or np.random.default_rng(42)
    xm = (x0 + x1) / 2
    span = abs(x1 - x0)

    if abs(y0 - yt) < 1e-6 and abs(y1 - yt) < 1e-6:
        # both top → arc over
        ctrl = (xm, yt + span * 0.55)
    elif abs(y0 - yb) < 1e-6 and abs(y1 - yb) < 1e-6:
        # both bottom → arc under
        ctrl = (xm, yb - span * 0.55)
    else:
        # cross connection (top↔bottom) → arc through the gap between elements
        ctrl = (xm, (y0 + y1) / 2)

    bx, by = _bezier_pts(x0, y0, *ctrl, x1, y1)
    # High jitter — a hand-drawn loop wobbles noticeably
    draw_4b_outline(ax, bx, by, jitter=jitter * 3.5, linewidth=1.1, alpha=0.68,
                    zorder=6, rng=rng)


def draw_topology_row(ax, elements, element_width=0.85, element_height=2.2,
                      gap=0.55, cx0=0.0, cy=0.0, start_direction=1,
                      jitter=0.006, rng=None):
    """Compose a horizontal topology row: cylinders, arrows, and loop connectors.

    elements: list of 'helix' or 'strand' type strings.

    Directions are assigned automatically so that consecutive elements always
    connect at the same end (top→top or bottom→bottom) — no cross-connections.
    Each element alternates direction relative to its predecessor.
    """
    rng = rng or np.random.default_rng(42)

    # Auto-assign directions: alternate so each connector is same-end
    directions = []
    d = start_direction
    for _ in elements:
        directions.append(d)
        d = -d

    step = element_width + gap
    cxs  = [cx0 + i * step for i in range(len(elements))]
    yt   = cy + element_height / 2
    yb   = cy - element_height / 2

    # ── draw secondary-structure elements ─────────────────────────────────────
    for i, etype in enumerate(elements):
        seed = int(rng.integers(0, 99999))
        el_rng = np.random.default_rng(seed)
        cx = cxs[i]
        # Per-element variation so elements don't look copy-pasted:
        # slightly different hatch angle and outline jitter each time
        el_angle_offset = float(el_rng.uniform(-8, 8))
        el_jitter = jitter * float(el_rng.uniform(0.82, 1.22))
        if etype == 'helix':
            draw_pencil_cylinder(ax, cx=cx, cy=cy,
                                 width=element_width * 0.72,
                                 height=element_height,
                                 jitter=el_jitter,
                                 angle_offset=el_angle_offset,
                                 rng=el_rng)
        elif etype == 'strand':
            draw_pencil_arrow(ax, cx=cx, cy=cy,
                              width=element_width * 0.88,
                              height=element_height,
                              direction=directions[i],
                              jitter=el_jitter,
                              angle_offset=el_angle_offset,
                              rng=el_rng)

    # ── draw loop connectors (always same-end: top→top or bottom→bottom) ──────
    for i in range(len(elements) - 1):
        dir_curr = directions[i]
        dir_next = directions[i + 1]

        y_exit  = yt if dir_curr == +1 else yb   # exit end of element i
        y_entry = yb if dir_next == +1 else yt   # entry end of element i+1

        loop_rng = np.random.default_rng(int(rng.integers(0, 99999)))
        _draw_loop_connector(ax,
                             cxs[i],     y_exit,
                             cxs[i + 1], y_entry,
                             yt, yb,
                             jitter=jitter * 0.8,
                             rng=loop_rng)
