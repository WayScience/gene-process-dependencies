# NF1 / MPNST summary figures (`10.mpnst-summary-figures`)

This module generates publication summary figures for the Largaespada lab *NF1* / *SUZ12* malignant peripheral nerve sheath tumor (MPNST) CRISPR knockout screen, synthesizing the BioBombe encoding ([8.apply-biobombe-new-data](../8.apply-biobombe-new-data/)) and connectivity search + PRISM drug correlation analyses ([9.network-projection](../9.network-projection/)).

![Workflow overview: 8 peripheral nerve, Schwann cell, and MPNST cell line models spanning increasing NF1 and SUZ12 mutation severity undergo a genome-wide CRISPR gene dependency assay, are normalized and aligned with Chronos to DepMap 24Q2, encoded with the pretrained BioBombe model into gene process dependencies, and interpreted via Reactome/CORUM connectivity search, PRISM drug viability correlation, and single-gene comparisons to nominate potential new targets and cytotoxic drugs for NF1](visualize/workflow_diagram.png)

## Figures and notebooks

Run notebooks and scripts with `10.mpnst-summary-figures/` as the working directory:

| Order | Notebook / Script | Outputs | Description |
| :---- | :---------------- | :------ | :---------- |
| 0 | [0.workflow-diagram.ipynb](0.workflow-diagram.ipynb) (`nbconverted/0.workflow-diagram.py`) | `visualize/workflow_diagram.{png,pdf}` | One-glance experimental and computational workflow schematic built with the official BioBombe logo (`assets/biobombe_logo.png`) and custom vector biological icons (`utils/workflow_icons.py`) |
