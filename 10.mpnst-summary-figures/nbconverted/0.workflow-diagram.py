#!/usr/bin/env python
# coding: utf-8

# # Workflow diagram: NF1 / MPNST CRISPR screen, BioBombe, and connectivity search
# 
# Generates a clean, one-glance overview (`visualize/workflow_diagram.png` and `.pdf`) answering *What did we do, and what did we find?* using the official BioBombe logo (`assets/biobombe_logo.png`), the Way Lab brand accent (`#BF0A30`), and minimalist vector biological icons (`utils/workflow_icons.py`).

# In[1]:


import pathlib
import sys

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

sys.path.insert(0, "utils")
from workflow_icons import (
    AMBER,
    CORAL,
    INK,
    SLATE_BLUE,
    SUB_INK,
    TEAL,
    TEAL_DARK,
    TEAL_LIGHT,
    WAYLAB_RED,
    draw_bipartite_network_icon,
    draw_clean_arrow,
    draw_crispr_dna_icon,
    draw_cylinder,
    draw_drug_plate_icon,
    draw_matrix_grid_icon,
    draw_peripheral_nerve_icon,
    draw_petri_and_depletion_icon,
    draw_pill_icon,
    draw_protein_complex_icon,
    draw_schwann_cell_icon,
    draw_single_gene_icon,
    draw_soft_panel,
    draw_tumor_cluster_icon,
    place_biobombe_logo,
)

mpl.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]


def draw_step_badge(ax, x, y, num, title):
    """Prominent Way Lab (#BF0A30) circular step badge + bold sentence-case heading."""
    r = 2.75
    ax.add_patch(mpatches.Circle((x + r, y), r, facecolor=WAYLAB_RED, edgecolor="none", zorder=6))
    ax.text(x + r, y, num, ha="center", va="center", fontsize=14.5, fontweight="bold", color="#ffffff", zorder=7)
    ax.text(x + 2 * r + 1.6, y, title, ha="left", va="center", fontsize=15.0, fontweight="bold", color=INK, zorder=7)


def build_workflow_figure():
    fig, ax = plt.subplots(figsize=(20.8, 9.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.set_xlim(0, 208)
    ax.set_ylim(0, 92)
    ax.set_aspect("equal")
    ax.axis("off")

    logo_path = pathlib.Path("assets/biobombe_logo.png")

    # =========================================================================
    # 1. CELL LINE MODELS (TOP-LEFT — PURE WHITESPACE GROUPING, NO GREY BOX)
    # =========================================================================
    draw_step_badge(ax, 3.2, 85.8, "1", "Cell line models")

    draw_clean_arrow(
        ax,
        (27.8, 79.8),
        (69.5, 79.8),
        label="Increasing mutation severity",
        label_offset=(0.0, 2.2),
        color="#334155",
        lw=1.8,
        fontsize=10.5,
    )

    # Left column header (Cell type / Origin)
    ax.text(3.6, 75.0, "Cell type", ha="left", va="center", fontsize=11.0, fontweight="bold", color=INK)
    ax.text(3.6, 71.7, "Origin", ha="left", va="center", fontsize=10.2, color=SUB_INK)
    ax.plot([3.6, 24.5], [69.5, 69.5], color="#94a3b8", lw=2.0)

    # Mutation status columns
    cols = [
        (33.5, "Wild-type", "NF1+ SUZ12+", TEAL_DARK),
        (48.8, "Single-hit", "NF1− SUZ12+", AMBER),
        (64.2, "Double-hit", "NF1− SUZ12−", CORAL),
    ]
    for cx, ctitle, cmut, ccol in cols:
        ax.text(cx, 75.0, ctitle, ha="center", va="center", fontsize=11.2, fontweight="bold", color=INK)
        ax.text(cx, 71.7, cmut, ha="center", va="center", fontsize=10.0, fontweight="bold", color=ccol)
        ax.plot([cx - 5.8, cx + 5.8], [69.5, 69.5], color=ccol, lw=2.2)

    # Explicit spanning cue identifying grid entries as cell line names
    ax.plot([27.7, 40.2], [66.2, 66.2], color="#cbd5e1", lw=1.2)
    ax.text(48.8, 66.2, "Cell line names", ha="center", va="center", fontsize=10.2, color=SUB_INK)
    ax.plot([57.4, 70.0], [66.2, 66.2], color="#cbd5e1", lw=1.2)

    # Row 1: Immortalized peripheral nerve
    r1_y = 60.4
    draw_peripheral_nerve_icon(ax, 6.2, r1_y, scale=1.06, z=5)
    ax.text(10.0, r1_y + 1.4, "Peripheral nerve", ha="left", va="center", fontsize=11.0, fontweight="bold", color=INK)
    ax.text(10.0, r1_y - 1.7, "Immortalized", ha="left", va="center", fontsize=10.0, color=SUB_INK)
    ax.text(33.5, r1_y, "iPN1L", ha="center", va="center", fontsize=11.2, fontweight="bold", color=INK)
    ax.text(48.8, r1_y, "iPN2J", ha="center", va="center", fontsize=11.2, fontweight="bold", color=INK)
    ax.text(64.2, r1_y, "iPN3D", ha="center", va="center", fontsize=11.2, fontweight="bold", color=INK)

    ax.plot([3.6, 70.0], [55.6, 55.6], color="#e2e8f0", lw=1.0)

    # Row 2: Immortalized Schwann cell
    r2_y = 50.8
    draw_schwann_cell_icon(ax, 6.2, r2_y, scale=1.06, z=5)
    ax.text(10.0, r2_y + 1.4, "Schwann cell", ha="left", va="center", fontsize=11.0, fontweight="bold", color=INK)
    ax.text(10.0, r2_y - 1.7, "Immortalized", ha="left", va="center", fontsize=10.0, color=SUB_INK)
    ax.text(33.5, r2_y, "—", ha="center", va="center", fontsize=12.0, color="#94a3b8", fontweight="bold")
    ax.text(48.8, r2_y, "iHSC1L_C3", ha="center", va="center", fontsize=10.6, fontweight="bold", color=INK)
    ax.text(64.2, r2_y, "iHSC1L_F12", ha="center", va="center", fontsize=10.6, fontweight="bold", color=INK)

    ax.plot([3.6, 70.0], [46.0, 46.0], color="#e2e8f0", lw=1.0)

    # Row 3: Tumor-derived MPNST
    r3_y = 41.0
    draw_tumor_cluster_icon(ax, 6.2, r3_y, scale=1.08, z=5)
    ax.text(10.0, r3_y + 1.4, "MPNST", ha="left", va="center", fontsize=11.0, fontweight="bold", color=INK)
    ax.text(10.0, r3_y - 1.7, "Tumor-derived", ha="left", va="center", fontsize=10.0, color=SUB_INK)
    ax.text(33.5, r3_y, "STS-26T", ha="center", va="center", fontsize=11.0, fontweight="bold", color=INK)
    ax.text(48.8, r3_y, "—", ha="center", va="center", fontsize=12.0, color="#94a3b8", fontweight="bold")
    ax.text(64.2, r3_y + 1.6, "S462", ha="center", va="center", fontsize=11.0, fontweight="bold", color=INK)
    ax.text(64.2, r3_y - 1.8, "ST88-14", ha="center", va="center", fontsize=11.0, fontweight="bold", color=INK)

    # Open whitespace transition 1 -> 2
    draw_clean_arrow(
        ax,
        (36.0, 36.2),
        (36.0, 28.2),
        label="CRISPR knockout screen",
        label_offset=(2.0, 0.0),
        ha="left",
        lw=2.2,
        fontsize=10.8,
    )

    # =========================================================================
    # 2. CRISPR GENE DEPENDENCY ASSAY (COMPACT ROW -> NF1 DEPENDENCY SCREEN)
    # =========================================================================
    draw_step_badge(ax, 3.2, 24.4, "2", "CRISPR gene dependency assay")

    draw_crispr_dna_icon(ax, 11.2, 15.2, scale=1.10, z=5)
    ax.text(11.2, 7.6, "Genome-wide\nknockout", ha="center", va="center", fontsize=11.0, fontweight="bold", color=INK)

    draw_clean_arrow(
        ax,
        (18.2, 15.2),
        (26.4, 15.2),
        label="Culture &\nsequence",
        label_offset=(0.0, 3.6),
        lw=1.9,
        fontsize=10.2,
    )

    draw_petri_and_depletion_icon(ax, 35.8, 15.4, scale=1.08, z=5)
    ax.text(35.8, 8.2, "Quantify gene\nessentiality", ha="center", va="center", fontsize=11.0, fontweight="bold", color=INK)
    ax.text(35.8, 3.6, "Cell survival impact", ha="center", va="center", fontsize=10.0, color=SUB_INK)

    draw_clean_arrow(
        ax,
        (45.0, 15.2),
        (52.4, 15.2),
        label="Score",
        label_offset=(0.0, 2.5),
        lw=1.9,
        fontsize=10.2,
    )

    draw_cylinder(ax, 59.0, 15.8, 7.6, 9.8, color="#fed7aa", edge="#9a3412", z=5)
    ax.text(59.0, 7.6, "NF1 dependency\nscreen", ha="center", va="center", fontsize=11.2, fontweight="bold", color="#9a3412")

    # =========================================================================
    # 3. DEPMAP & BIOBOMBE (CLEAR BIOBOMBE -> GENE PROCESS DEPENDENCIES FLOW)
    # =========================================================================
    draw_step_badge(ax, 80.5, 85.8, "3", "DepMap & BioBombe")

    # Top-center of 3: Official BioBombe logo in wide-open whitespace
    place_biobombe_logo(ax, logo_path, cx=107.0, cy=75.6, zoom=0.070, zorder=8)
    ax.text(107.0, 69.5, "Pretrained model (Curd et al., 2026)", ha="center", va="center", fontsize=10.1, color=SUB_INK)

    # Middle-left of 3: DepMap 24Q2 reference corpus
    draw_cylinder(ax, 85.0, 50.8, 8.0, 10.0, color="#99f6e4", edge=TEAL_DARK, z=5)
    ax.text(85.0, 42.6, "DepMap 24Q2", ha="center", va="center", fontsize=11.4, fontweight="bold", color=INK)
    ax.text(85.0, 39.3, "Reference corpus", ha="center", va="center", fontsize=10.2, color=SUB_INK)

    # Arrow from DepMap 24Q2 UP-RIGHT to BioBombe
    draw_clean_arrow(
        ax,
        (86.5, 57.0),
        (96.8, 67.6),
        label="Trained on",
        label_offset=(-5.6, 1.2),
        lw=2.0,
        fontsize=10.3,
    )

    # Arrow from Stage 2 NF1 dependency screen -> Stage 3 Aligned NF1 data
    draw_clean_arrow(
        ax,
        (63.8, 15.8),
        (86.2, 15.8),
        label="Normalize & align\nwith Chronos",
        label_offset=(0.4, 3.9),
        lw=2.2,
        fontsize=10.4,
    )

    # Arrow from DepMap 24Q2 DOWN to Aligned NF1 data
    draw_clean_arrow(
        ax,
        (85.4, 37.2),
        (89.2, 20.4),
        label="24Q2\nreference",
        label_offset=(-5.6, -0.2),
        lw=2.0,
        fontsize=10.2,
    )

    # Bottom-left/center of 3: Aligned NF1 data (single-gene scores)
    draw_matrix_grid_icon(ax, 91.5, 15.8, w=8.4, h=5.6, palette="slate", z=5)
    ax.text(91.5, 9.2, "Aligned NF1 data", ha="center", va="center", fontsize=11.4, fontweight="bold", color=INK)
    ax.text(91.5, 5.9, "Single-gene scores", ha="center", va="center", fontsize=10.2, color=SUB_INK)

    # Arrow from Aligned NF1 data UP-RIGHT into BioBombe
    draw_clean_arrow(
        ax,
        (94.6, 19.8),
        (104.8, 67.2),
        label="Encode\nscreen",
        label_pos=0.58,
        label_offset=(-4.8, 1.0),
        lw=2.0,
        fontsize=10.3,
    )

    # Direct prominent vertical output arrow from BioBombe -> Gene process dependencies
    draw_clean_arrow(
        ax,
        (116.2, 67.2),
        (116.2, 48.6),
        label="Outputs",
        label_offset=(-5.2, 0.4),
        color=TEAL_DARK,
        lw=2.7,
        fontsize=10.8,
    )

    # Middle-right of 3: Gene process dependencies (BioBombe output)
    draw_matrix_grid_icon(ax, 116.2, 44.5, w=8.8, h=6.0, palette="teal", z=5)
    ax.text(
        116.2,
        36.4,
        "Gene process\ndependencies",
        ha="center",
        va="center",
        fontsize=11.6,
        fontweight="bold",
        color=TEAL_DARK,
    )
    ax.text(
        116.2,
        31.0,
        "Co-essential gene groups",
        ha="center",
        va="center",
        fontsize=10.2,
        color=SUB_INK,
    )

    # =========================================================================
    # 4. INTERPRETATION & FINDINGS (PURE WHITESPACE + "WHAT WE FOUND" BOX)
    # =========================================================================
    draw_step_badge(ax, 141.5, 85.8, "4", "Interpretation & findings")

    # (A) Connectivity search (Reactome & CORUM network projection)
    draw_clean_arrow(
        ax,
        (121.6, 46.8),
        (146.4, 70.0),
        label="Map\nprocesses",
        label_pos=0.46,
        label_offset=(-4.8, 3.4),
        rad=-0.07,
        lw=2.1,
        fontsize=10.4,
    )
    draw_bipartite_network_icon(ax, 153.2, 70.6, w=8.8, h=6.4, z=5)
    ax.text(153.2, 63.6, "Connectivity search", ha="center", va="center", fontsize=11.4, fontweight="bold", color=INK)
    ax.text(
        153.2,
        58.8,
        "Reactome & CORUM\nnetwork projection",
        ha="center",
        va="center",
        fontsize=10.0,
        color=SUB_INK,
    )

    # (B) PRISM drug assay (pooled drug viability screen)
    draw_clean_arrow(
        ax,
        (121.6, 44.5),
        (144.0, 44.5),
        label="Correlate\nviability",
        label_offset=(0.0, 3.8),
        lw=2.1,
        fontsize=10.4,
    )
    draw_cylinder(ax, 148.8, 44.5, 5.6, 7.6, color="#bae6fd", edge=SLATE_BLUE, z=5)
    draw_drug_plate_icon(ax, 156.8, 44.5, w=7.4, h=5.0, z=5)
    ax.text(153.2, 37.2, "PRISM drug assay", ha="center", va="center", fontsize=11.4, fontweight="bold", color=INK)
    ax.text(
        153.2,
        32.4,
        "Pooled drug\nviability screen",
        ha="center",
        va="center",
        fontsize=10.0,
        color=SUB_INK,
    )

    # (C) Single-gene dependencies
    draw_clean_arrow(
        ax,
        (96.8, 15.8),
        (146.2, 15.8),
        label="Analyze single genes",
        label_offset=(1.5, 2.7),
        lw=2.1,
        fontsize=10.5,
    )
    draw_single_gene_icon(ax, 153.2, 16.4, w=8.4, h=5.0, z=5)
    ax.text(
        153.2,
        9.6,
        "Single-gene\ndependencies",
        ha="center",
        va="center",
        fontsize=11.4,
        fontweight="bold",
        color=INK,
    )
    ax.text(153.2, 4.6, "Individual gene knockouts", ha="center", va="center", fontsize=10.0, color=SUB_INK)

    # RIGHT-HAND FINDINGS SUMMARY BOX ("What we found" — kept per user feedback)
    draw_soft_panel(
        ax, 177.8, 5.5, 27.5, 73.0, facecolor="#ffffff", edgecolor=TEAL, lw=2.3, radius=2.2, zorder=3
    )
    ax.text(
        191.55,
        74.2,
        "What we found",
        ha="center",
        va="center",
        fontsize=13.8,
        fontweight="bold",
        color=TEAL_DARK,
        zorder=5,
    )
    ax.plot([180.8, 202.3], [70.6, 70.6], color=TEAL_LIGHT, lw=2.2, zorder=4)

    # Finding 1: Potential new targets for NF1 (pathways & protein complexes)
    draw_clean_arrow(
        ax, (159.5, 69.8), (177.0, 61.2), label="Identify", label_offset=(1.4, 3.3), lw=2.0, fontsize=10.4
    )
    draw_protein_complex_icon(ax, 191.55, 62.6, scale=1.24, z=5)
    ax.text(
        191.55,
        51.8,
        "Potential new\ntargets for NF1",
        ha="center",
        va="center",
        fontsize=11.8,
        fontweight="bold",
        color=INK,
        zorder=5,
    )
    ax.text(
        191.55,
        44.0,
        "Vulnerable pathways &\nprotein complexes",
        ha="center",
        va="center",
        fontsize=10.1,
        color=SUB_INK,
        zorder=5,
    )

    ax.plot([181.0, 202.1], [38.4, 38.4], color="#e2e8f0", lw=1.2, zorder=4)

    # Finding 2: Potential new cytotoxic drugs for NF1
    draw_clean_arrow(
        ax,
        (162.1, 43.8),
        (177.0, 32.8),
        label="Prioritize",
        label_pos=0.38,
        label_offset=(2.2, 3.4),
        lw=2.0,
        fontsize=10.4,
    )
    draw_clean_arrow(
        ax, (159.5, 16.4), (177.0, 22.8), label="Compare", label_offset=(1.0, -3.3), lw=2.0, fontsize=10.4
    )
    draw_pill_icon(ax, 191.55, 31.6, scale=1.45, angle=26, z=5)
    ax.text(
        191.55,
        21.2,
        "Potential new\ncytotoxic drugs",
        ha="center",
        va="center",
        fontsize=11.8,
        fontweight="bold",
        color=INK,
        zorder=5,
    )
    ax.text(
        191.55,
        13.2,
        "Compounds killing\nNF1-mutant cells",
        ha="center",
        va="center",
        fontsize=10.1,
        color=SUB_INK,
        zorder=5,
    )

    return fig


output_dir = pathlib.Path("visualize")
output_dir.mkdir(parents=True, exist_ok=True)

fig = build_workflow_figure()
png_path = output_dir / "workflow_diagram.png"
pdf_path = output_dir / "workflow_diagram.pdf"
fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
fig.savefig(pdf_path, bbox_inches="tight", facecolor="#ffffff")
plt.close(fig)
print(f"Saved workflow diagram to {png_path} and {pdf_path}")

from IPython.display import Image, display
display(Image(filename=str(png_path)))

