"""Shared matplotlib style for the figures.

Importing this module sets a Times-New-Roman-first serif stack on the global
rcParams so every figure matches the manuscript body font. Times New Roman
itself is not installed on the training hosts; Nimbus Roman and Liberation
Serif are metric-compatible clones and render essentially identically, so
they sit next in the fallback list and the real font is picked up
automatically on a machine that has it.

`paper_colors` imports this module, so any figure script that pulls in
the palette also gets the font. Scripts that do not need the
palette import this module directly.
"""
from __future__ import annotations

import matplotlib

# "Times New Roman" first so a host that has it uses the real face; the rest
# are visually-Times fallbacks in descending fidelity.
SERIF_STACK = [
    "Times New Roman",
    "Nimbus Roman",
    "Liberation Serif",
    "Tinos",
    "DejaVu Serif",
]

_APPLIED = False


def apply_paper_style() -> None:
    """Sets the serif font stack on the global matplotlib rcParams once."""
    global _APPLIED
    if _APPLIED:
        return
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": SERIF_STACK,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        # Embed real fonts (not type-3) so the PDF is print-shop safe.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    _APPLIED = True


apply_paper_style()
