"""
Clean, restrained vector biological and computational icons for
`0.workflow-diagram.ipynb`, designed for a minimalist one-glance schematic
paired with the official BioBombe logo (`assets/biobombe_logo.png`).

Palette:
  - Way Lab Accent:   #BF0A30 (WayScience official brand hex)
  - Deep Slate Ink:   #0f172a / #334155
  - BioBombe Teal:    #00897b / #e0f2f1
  - Warm Amber/Coral: #d97706 / #be123c (mutation progression & screen highlights)
"""

import numpy as np
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.path import Path

WAYLAB_RED = "#BF0A30"
INK = "#0f172a"
SUB_INK = "#334155"
TEAL = "#00897b"
TEAL_DARK = "#00695c"
TEAL_LIGHT = "#e0f2f1"
AMBER = "#d97706"
AMBER_LIGHT = "#fef3c7"
CORAL = "#be123c"
CORAL_LIGHT = "#ffe4e6"
SLATE_BLUE = "#0369a1"
SLATE_LIGHT = "#f1f5f9"


def draw_soft_panel(ax, x, y, w, h, facecolor="#f8fafc", edgecolor="none", lw=1.2, radius=2.2, zorder=1):
    """Minimalist soft zone backdrop (no drop-shadow clutter)."""
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(box)
    return box


def draw_clean_arrow(
    ax,
    start,
    end,
    label="",
    label_pos=0.5,
    label_offset=(0.0, 1.4),
    rad=0.0,
    color="#334155",
    lw=2.0,
    fontsize=9.3,
    ha="center",
    va="center",
    bidirectional=False,
    shrink=1.0,
    white_halo=False,
    zorder=10,
):
    """Clean editorial arrow with borderless typographic label (no pill-box clutter)."""
    style = "<|-|>,head_length=6.2,head_width=3.8" if bidirectional else "-|>,head_length=6.5,head_width=3.9"
    arrow = mpatches.FancyArrowPatch(
        start,
        end,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        linewidth=lw,
        color=color,
        shrinkA=shrink,
        shrinkB=shrink,
        zorder=zorder,
    )
    ax.add_patch(arrow)

    if label:
        x0, y0 = start
        x1, y1 = end
        mx = (1 - label_pos) * x0 + label_pos * x1
        my = (1 - label_pos) * y0 + label_pos * y1
        if abs(rad) > 1e-4:
            dx, dy = x1 - x0, y1 - y0
            mx += rad * 0.45 * dy
            my += rad * 0.45 * (-dx)
        bbox_kw = (
            dict(boxstyle="round,pad=0.12", facecolor="#ffffff", edgecolor="none", alpha=0.92)
            if white_halo
            else None
        )
        ax.text(
            mx + label_offset[0],
            my + label_offset[1],
            label,
            ha=ha,
            va=va,
            fontsize=fontsize,
            fontweight="bold",
            color=INK,
            linespacing=1.1,
            bbox=bbox_kw,
            zorder=zorder + 2,
        )
    return arrow


def place_biobombe_logo(ax, logo_path, cx, cy, zoom=0.082, zorder=8):
    """Embed the official high-resolution BioBombe logo cleanly at `(cx, cy)`."""
    img = mpimg.imread(str(logo_path))
    oi = OffsetImage(img, zoom=zoom, interpolation="lanczos")
    ab = AnnotationBbox(oi, (cx, cy), frameon=False, zorder=zorder)
    ax.add_artist(ab)


def draw_cylinder(ax, cx, cy, w, h, color="#99f6e4", edge=INK, z=5, lw=1.6):
    """Clean database cylinder icon."""
    ry = w * 0.20
    body_h = h - 2 * ry
    y_bot = cy - body_h / 2
    y_top = cy + body_h / 2

    ax.add_patch(mpatches.Ellipse((cx, y_bot), w, 2 * ry, facecolor=color, edgecolor=edge, linewidth=lw, zorder=z))
    ax.add_patch(mpatches.Rectangle((cx - w / 2, y_bot), w, body_h, facecolor=color, edgecolor="none", zorder=z + 0.1))
    ax.add_patch(
        mpatches.Rectangle(
            (cx - w * 0.35, y_bot), w * 0.16, body_h * 0.95, facecolor="#ffffff", edgecolor="none", alpha=0.32, zorder=z + 0.15
        )
    )
    ax.plot([cx - w / 2, cx - w / 2], [y_bot, y_top], color=edge, lw=lw, zorder=z + 0.2)
    ax.plot([cx + w / 2, cx + w / 2], [y_bot, y_top], color=edge, lw=lw, zorder=z + 0.2)
    ax.add_patch(mpatches.Ellipse((cx, y_top), w, 2 * ry, facecolor=color, edgecolor=edge, linewidth=lw, zorder=z + 0.3))
    ax.add_patch(
        mpatches.Ellipse((cx, y_top), w * 0.82, 2 * ry * 0.72, facecolor="#ffffff", edgecolor="none", alpha=0.28, zorder=z + 0.35)
    )


def draw_peripheral_nerve_icon(ax, cx, cy, scale=1.0, z=5):
    """Biological icon: Myelinated peripheral nerve fascicle."""
    r = 2.4 * scale
    ax.add_patch(mpatches.Circle((cx, cy), r, facecolor="#e0f2f1", edgecolor=TEAL_DARK, lw=1.4, zorder=z))
    for ox, oy in [(-0.85 * scale, 0.65 * scale), (0.9 * scale, 0.55 * scale), (0.0, -0.9 * scale)]:
        fx, fy = cx + ox, cy + oy
        ax.add_patch(mpatches.Circle((fx, fy), 0.78 * scale, facecolor="#80cbc4", edgecolor=TEAL_DARK, lw=0.9, zorder=z + 0.1))
        ax.add_patch(mpatches.Circle((fx, fy), 0.30 * scale, facecolor="#f59e0b", edgecolor=INK, lw=0.7, zorder=z + 0.2))


def draw_schwann_cell_icon(ax, cx, cy, scale=1.0, z=5):
    """Biological icon: Bipolar Schwann cell ensheathing an axon fiber."""
    s = scale * 0.78
    ang = np.deg2rad(20)
    ca, sa = np.cos(ang), np.sin(ang)

    def rot(px, py):
        return (cx + (px * ca - py * sa) * s, cy + (px * sa + py * ca) * s)

    p0, p1 = rot(-4.0, 0.0), rot(4.0, 0.0)
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#f59e0b", lw=2.3, solid_capstyle="round", zorder=z)

    raw = [
        (-3.6, 0.0), (-2.2, 0.45), (-1.1, 1.55), (0.0, 1.6),
        (1.1, 1.55), (2.2, 0.45), (3.6, 0.0),
        (2.2, -0.45), (1.1, -1.35), (0.0, -1.4),
        (-1.1, -1.35), (-2.2, -0.45), (-3.6, 0.0),
    ]
    codes = [
        Path.MOVETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
    ]
    ax.add_patch(
        mpatches.PathPatch(
            Path([rot(x, y) for x, y in raw], codes),
            facecolor="#bae6fd",
            edgecolor=SLATE_BLUE,
            lw=1.35,
            zorder=z + 0.1,
        )
    )
    ax.add_patch(
        mpatches.Ellipse(rot(0.0, 0.2), 2.1 * s, 1.0 * s, angle=20, facecolor="#0284c7", edgecolor=INK, lw=0.9, zorder=z + 0.2)
    )


def draw_tumor_cluster_icon(ax, cx, cy, scale=1.0, z=5):
    """Biological icon: Pleomorphic MPNST tumor cell cluster."""
    s = scale * 0.78
    cells = [
        (-1.15 * s, -0.5 * s, 2.3 * s, 1.9 * s, 18, "#fecdd3"),
        (1.1 * s, -0.6 * s, 2.4 * s, 1.95 * s, -22, "#fda4af"),
        (0.05 * s, 0.95 * s, 2.5 * s, 2.0 * s, 12, "#ffe4e6"),
        (-0.08 * s, -0.05 * s, 2.2 * s, 1.9 * s, -8, "#fb7185"),
    ]
    for idx, (ox, oy, w, h, ang, fc) in enumerate(cells):
        ax.add_patch(mpatches.Ellipse((cx + ox, cy + oy), w, h, angle=ang, facecolor=fc, edgecolor=CORAL, lw=1.15, zorder=z + idx * 0.1))
        ax.add_patch(
            mpatches.Ellipse((cx + ox, cy + oy), w * 0.44, h * 0.42, angle=ang, facecolor="#881337", alpha=0.85, zorder=z + idx * 0.1 + 0.05)
        )


def draw_crispr_dna_icon(ax, cx, cy, scale=1.0, z=5):
    """Biological icon: Cas9-sgRNA cleaving genomic DNA double helix."""
    s = scale
    ax.add_patch(mpatches.Ellipse((cx + 0.3 * s, cy + 0.95 * s), 4.8 * s, 2.8 * s, angle=10, facecolor="#fde68a", edgecolor="#b45309", lw=1.25, zorder=z))
    ax.add_patch(mpatches.Ellipse((cx + 0.45 * s, cy - 0.85 * s), 4.5 * s, 2.5 * s, angle=-8, facecolor="#fcd34d", edgecolor="#b45309", lw=1.25, zorder=z + 0.05))

    xs = np.linspace(cx - 5.4 * s, cx + 5.4 * s, 100)
    phase = (xs - cx) / (1.35 * s)
    y1 = cy + 0.98 * s * np.sin(phase)
    y2 = cy - 0.98 * s * np.sin(phase)

    cut_x = cx + 0.45 * s
    for rx in np.linspace(cx - 4.8 * s, cx + 4.8 * s, 15):
        if abs(rx - cut_x) < 0.65 * s:
            continue
        rp = (rx - cx) / (1.35 * s)
        ax.plot([rx, rx], [cy - 0.98 * s * np.sin(rp), cy + 0.98 * s * np.sin(rp)], color="#64748b", lw=0.9, zorder=z + 0.15)

    for mask in (xs < cut_x - 0.38 * s, xs > cut_x + 0.38 * s):
        ax.plot(xs[mask], y1[mask], color=SLATE_BLUE, lw=1.9, solid_capstyle="round", zorder=z + 0.3)
        ax.plot(xs[mask], y2[mask], color=TEAL, lw=1.9, solid_capstyle="round", zorder=z + 0.3)

    # sgRNA hairpin + cut spark
    gx = np.array([cut_x - 1.3 * s, cut_x + 0.15 * s, cut_x + 1.25 * s, cut_x + 1.85 * s])
    gy = np.array([cy + 0.15 * s, cy + 0.15 * s, cy + 2.1 * s, cy + 2.75 * s])
    ax.plot(gx, gy, color=CORAL, lw=1.75, solid_capstyle="round", zorder=z + 0.4)
    ax.add_patch(mpatches.Circle((cut_x + 1.65 * s, cy + 2.75 * s), 0.45 * s, facecolor="none", edgecolor=CORAL, lw=1.55, zorder=z + 0.4))


def draw_petri_and_depletion_icon(ax, cx, cy, scale=1.0, z=5):
    """Compact combined icon: Pooled cell fitness dish + essentiality depletion tail."""
    s = scale
    # Left: compact culture dish
    dx = cx - 3.6 * s
    ax.add_patch(mpatches.Ellipse((dx, cy - 0.3 * s), 6.2 * s, 2.8 * s, facecolor="#f1f5f9", edgecolor=INK, lw=1.25, zorder=z))
    ax.add_patch(mpatches.Ellipse((dx, cy - 0.2 * s), 5.6 * s, 2.2 * s, facecolor="#e0f2f1", edgecolor="#80cbc4", lw=0.8, zorder=z + 0.05))
    for ox, oy, col in [(-1.5, 0.0, TEAL), (-0.2, 0.35, SLATE_BLUE), (1.2, -0.25, TEAL_DARK)]:
        ax.add_patch(mpatches.Circle((dx + ox * s, cy + oy * s), 0.46 * s, facecolor=col, edgecolor=INK, lw=0.85, zorder=z + 0.2))
    for ox, oy in [(-0.7, -0.5), (0.8, 0.4)]:
        px, py = dx + ox * s, cy + oy * s
        ax.add_patch(mpatches.Circle((px, py), 0.45 * s, facecolor="#ffffff", edgecolor=CORAL, lw=0.95, ls="--", zorder=z + 0.2))
    ax.add_patch(mpatches.Ellipse((dx, cy + 0.28 * s), 6.2 * s, 2.7 * s, facecolor="none", edgecolor=INK, lw=1.25, zorder=z + 0.3))

    # Right: crisp mini depletion density curve
    x0, w = cx + 0.4 * s, 6.4 * s
    y0, h = cy - 1.5 * s, 3.4 * s
    ax.plot([x0, x0 + w], [y0, y0], color=INK, lw=1.2, zorder=z + 0.2)
    xs = np.linspace(x0 + 0.2 * s, x0 + w - 0.2 * s, 80)
    u = (xs - (x0 + 0.2 * s)) / (w - 0.4 * s)
    ys = 0.38 * np.exp(-((u - 0.24) ** 2) / 0.016) + 0.95 * np.exp(-((u - 0.73) ** 2) / 0.018)
    yc = y0 + ys * h
    ax.fill_between(xs[u <= 0.48], y0, yc[u <= 0.48], color="#fda4af", alpha=0.75, zorder=z + 0.1)
    ax.fill_between(xs[u >= 0.46], y0, yc[u >= 0.46], color="#cbd5e1", alpha=0.6, zorder=z + 0.1)
    ax.plot(xs, yc, color=INK, lw=1.35, zorder=z + 0.25)


def draw_matrix_grid_icon(ax, cx, cy, w=6.2, h=4.4, palette="teal", z=5):
    """Clean miniature heatmap/matrix icon distinguishing aligned gene vs. process matrices."""
    rows, cols = (4, 5) if palette == "teal" else (3, 4)
    x0, y0 = cx - w / 2, cy - h / 2
    cw, ch = w / cols, h / rows
    shades = (
        ["#e0f2f1", "#80cbc4", "#26a69a", "#00897b", "#b2dfdb"]
        if palette == "teal"
        else ["#f1f5f9", "#cbd5e1", "#fda4af", "#94a3b8", "#e2e8f0"]
    )
    rng = np.random.default_rng(7 if palette == "teal" else 19)
    for r in range(rows):
        for c in range(cols):
            col = shades[int(rng.integers(0, len(shades)))]
            ax.add_patch(
                mpatches.Rectangle(
                    (x0 + c * cw, y0 + r * ch), cw, ch, facecolor=col, edgecolor="#ffffff", lw=0.7, zorder=z + 0.1
                )
            )
    ax.add_patch(mpatches.Rectangle((x0, y0), w, h, facecolor="none", edgecolor=INK, lw=1.3, zorder=z + 0.2))


def draw_single_gene_icon(ax, cx, cy, w=6.6, h=3.8, z=5):
    """Crisp single-gene essentiality bar icon."""
    x0, y0 = cx - w / 2, cy - h / 2
    top_y = y0 + h - 0.3
    ax.plot([x0, x0 + w], [top_y, top_y], color=INK, lw=1.25, zorder=z + 0.2)
    vals = [0.78, 0.26, 0.92, 0.22, 0.68]
    cols = [CORAL, "#cbd5e1", CORAL, "#cbd5e1", "#fb7185"]
    bw = w / len(vals)
    for i, (v, c) in enumerate(zip(vals, cols)):
        bh = v * (h - 0.5)
        ax.add_patch(
            mpatches.Rectangle((x0 + i * bw + 0.18, top_y - bh), bw - 0.36, bh, facecolor=c, edgecolor=INK, lw=0.85, zorder=z + 0.15)
        )


def draw_bipartite_network_icon(ax, cx, cy, w=7.2, h=5.2, z=5):
    """Clean bipartite gene-to-pathway HetMech projection graph."""
    gx, px = cx - w * 0.36, cx + w * 0.36
    g_ys = np.linspace(cy - h * 0.38, cy + h * 0.38, 4)
    p_ys = np.linspace(cy - h * 0.30, cy + h * 0.30, 3)
    for gi, pi, active in [(0, 0, True), (1, 0, True), (1, 1, False), (2, 1, True), (2, 2, True), (3, 2, True)]:
        ax.plot(
            [gx, px],
            [g_ys[gi], p_ys[pi]],
            color=TEAL if active else "#cbd5e1",
            lw=1.6 if active else 0.9,
            ls="-" if active else "--",
            zorder=z + 0.1,
        )
    for gy in g_ys:
        ax.add_patch(mpatches.Circle((gx, gy), 0.56, facecolor="#80cbc4", edgecolor=INK, lw=1.0, zorder=z + 0.3))
    for py, col in zip(p_ys, [TEAL, SLATE_BLUE, AMBER]):
        ax.add_patch(mpatches.RegularPolygon((px, py), numVertices=6, radius=0.72, facecolor=col, edgecolor=INK, lw=1.0, zorder=z + 0.3))


def _closed_bezier_subunit(pts, facecolor, edgecolor=INK, lw=1.25, z=5):
    """Build a smooth organic folded protein subunit from cubic Bezier control points."""
    codes = [Path.MOVETO] + [Path.CURVE4] * (len(pts) - 1)
    return mpatches.PathPatch(Path(pts, codes), facecolor=facecolor, edgecolor=edgecolor, lw=lw, zorder=z)


def draw_protein_complex_icon(ax, cx, cy, scale=1.0, z=5):
    """Biological icon: Upstream signaling pathway cascade feeding into a folded multi-subunit protein complex."""
    s = scale

    # --- Left half: Branched signaling pathway cascade ---
    # Upstream signaling node 1 (receptor / upstream regulator)
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (cx - 6.5 * s, cy + 0.85 * s),
            2.4 * s,
            1.25 * s,
            boxstyle=f"round,pad=0,rounding_size={0.55 * s}",
            facecolor="#bae6fd",
            edgecolor=SLATE_BLUE,
            lw=1.2,
            zorder=z + 0.2,
        )
    )
    # Upstream signaling node 2
    ax.add_patch(
        mpatches.Ellipse(
            (cx - 5.3 * s, cy - 1.45 * s),
            2.3 * s,
            1.25 * s,
            facecolor="#b2dfdb",
            edgecolor=TEAL_DARK,
            lw=1.2,
            zorder=z + 0.2,
        )
    )

    # Converging pathway arrows into effector kinase
    for sy, ey in [(cy + 1.35 * s, cy + 0.35 * s), (cy - 1.35 * s, cy - 0.35 * s)]:
        ax.add_patch(
            mpatches.FancyArrowPatch(
                (cx - 4.0 * s, sy),
                (cx - 2.65 * s, ey),
                arrowstyle="-|>,head_length=4.2,head_width=2.6",
                lw=1.35,
                color=INK,
                shrinkA=0,
                shrinkB=0,
                zorder=z + 0.25,
            )
        )

    # Central phosphorylated pathway effector
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (cx - 2.6 * s, cy - 0.72 * s),
            2.35 * s,
            1.44 * s,
            boxstyle=f"round,pad=0,rounding_size={0.68 * s}",
            facecolor="#38bdf8",
            edgecolor=INK,
            lw=1.25,
            zorder=z + 0.3,
        )
    )
    # Phosphorylation "P" tag
    px_tag, py_tag = cx - 0.38 * s, cy + 0.90 * s
    ax.add_patch(
        mpatches.Circle((px_tag, py_tag), 0.60 * s, facecolor="#fef08a", edgecolor="#b45309", lw=1.0, zorder=z + 0.45)
    )
    ax.text(
        px_tag,
        py_tag,
        "P",
        ha="center",
        va="center",
        fontsize=6.6 * s,
        fontweight="bold",
        color="#78350f",
        zorder=z + 0.5,
    )

    # Pathway -> complex activation arrow
    ax.add_patch(
        mpatches.FancyArrowPatch(
            (cx - 0.1 * s, cy),
            (cx + 1.55 * s, cy),
            arrowstyle="-|>,head_length=4.8,head_width=3.0",
            lw=1.55,
            color=INK,
            shrinkA=0,
            shrinkB=0,
            zorder=z + 0.35,
        )
    )

    # --- Right half: Interlocking folded multi-subunit protein complex ---
    qx, qy = cx + 4.15 * s, cy

    def pt(dx, dy):
        return (qx + dx * s, qy + dy * s)

    # Subunit A: Kidney-shaped upper-left scaffold domain (Teal)
    sub_a = [
        pt(-2.35, 0.15),
        pt(-2.55, 1.35), pt(-1.35, 2.35), pt(-0.10, 2.05),
        pt(0.75, 1.85), pt(0.70, 0.85), pt(0.05, 0.55),
        pt(-0.65, 0.25), pt(-0.75, -0.35), pt(-1.55, -0.35),
        pt(-2.10, -0.35), pt(-2.25, -0.15), pt(-2.35, 0.15),
    ]
    ax.add_patch(_closed_bezier_subunit(sub_a, TEAL, z=z + 0.4))

    # Subunit B: Lobed upper-right regulatory domain (Soft Teal-Mint)
    sub_b = [
        pt(0.05, 0.70),
        pt(0.25, 1.85), pt(1.45, 2.25), pt(2.20, 1.35),
        pt(2.75, 0.65), pt(2.35, -0.25), pt(1.35, -0.15),
        pt(0.65, -0.10), pt(-0.05, 0.15), pt(0.05, 0.70),
    ]
    ax.add_patch(_closed_bezier_subunit(sub_b, "#4db6ac", z=z + 0.45))

    # Subunit C: Crescent lower-left docking domain (Slate Blue)
    sub_c = [
        pt(-2.20, -0.25),
        pt(-1.45, -0.15), pt(-0.75, 0.15), pt(-0.15, -0.35),
        pt(0.35, -0.85), pt(0.15, -1.95), pt(-0.85, -2.05),
        pt(-1.95, -2.15), pt(-2.65, -1.05), pt(-2.20, -0.25),
    ]
    ax.add_patch(_closed_bezier_subunit(sub_c, SLATE_BLUE, z=z + 0.42))

    # Subunit D: Globular catalytic domain with active-site cleft on lower-right (Amber)
    sub_d = [
        pt(-0.10, -0.20),
        pt(0.65, 0.25), pt(1.95, 0.20), pt(2.35, -0.60),
        pt(2.60, -1.35), pt(1.70, -2.20), pt(0.65, -1.95),
        pt(-0.15, -1.75), pt(-0.55, -0.55), pt(-0.10, -0.20),
    ]
    ax.add_patch(_closed_bezier_subunit(sub_d, "#f59e0b", z=z + 0.5))

    # Subtle 3D specular highlights on folded subunits
    for hx, hy, hw, hh, ha in [
        (-1.25, 1.42, 1.25, 0.42, 22),
        (1.35, 1.25, 1.05, 0.36, -24),
        (-1.35, -1.25, 1.05, 0.36, -18),
        (1.15, -0.75, 1.10, 0.38, 15),
    ]:
        ax.add_patch(
            mpatches.Ellipse(
                pt(hx, hy),
                hw * s,
                hh * s,
                angle=ha,
                facecolor="#ffffff",
                edgecolor="none",
                alpha=0.38,
                zorder=z + 0.55,
            )
        )


def draw_drug_plate_icon(ax, cx, cy, w=7.0, h=4.6, z=5):
    """Crisp multi-well compound screening plate."""
    x0, y0 = cx - w / 2, cy - h / 2
    ax.add_patch(mpatches.FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.5", facecolor="#ffffff", edgecolor=INK, lw=1.25, zorder=z))
    rows, cols = 3, 4
    active_wells = {(0, 2), (1, 1), (2, 3)}
    mild_wells = {(0, 0), (1, 3), (2, 1)}
    for r in range(rows):
        for c in range(cols):
            wx = x0 + 0.95 + c * ((w - 1.9) / (cols - 1))
            wy = y0 + 0.9 + r * ((h - 1.8) / (rows - 1))
            fc = CORAL if (r, c) in active_wells else ("#7dd3fc" if (r, c) in mild_wells else "#f1f5f9")
            ax.add_patch(mpatches.Circle((wx, wy), 0.48, facecolor=fc, edgecolor=INK, lw=0.7, zorder=z + 0.2))


def draw_pill_icon(ax, cx, cy, scale=1.0, angle=26, z=5):
    """Clean two-tone therapeutic capsule icon."""
    s = scale
    rad = np.deg2rad(angle)
    ux, uy = np.cos(rad), np.sin(rad)
    nx, ny = -uy, ux
    half_len = 1.45 * s
    r = 0.78 * s

    for sign, col in [(-1, TEAL_DARK), (1, "#fde68a")]:
        ex, ey = cx + sign * half_len * ux, cy + sign * half_len * uy
        ax.add_patch(mpatches.Circle((ex, ey), r, facecolor=col, edgecolor=INK, lw=1.25, zorder=z))
        poly = mpatches.Polygon(
            [(cx + r * nx, cy + r * ny), (ex + r * nx, ey + r * ny), (ex - r * nx, ey - r * ny), (cx - r * nx, cy - r * ny)],
            closed=True,
            facecolor=col,
            edgecolor="none",
            zorder=z + 0.05,
        )
        ax.add_patch(poly)
    for sgn in (-1, 1):
        ax.plot(
            [cx - half_len * ux + sgn * r * nx, cx + half_len * ux + sgn * r * nx],
            [cy - half_len * uy + sgn * r * ny, cy + half_len * uy + sgn * r * ny],
            color=INK,
            lw=1.25,
            zorder=z + 0.2,
        )
    ax.plot([cx - r * nx, cx + r * nx], [cy - r * ny, cy + r * ny], color=INK, lw=1.25, zorder=z + 0.2)
