"""Color palette shared by the figures.

Backbone colors (MODEL_COLORS, plus lighter variants for far-side limbs) and
protocol colors (SPLIT_COLORS) are defined once here.

Importing this module also applies the shared serif (Times New Roman) figure
style via paper_style, so importing the palette also gives a
script both the palette and the manuscript font.
"""

from cowpose import \
    paper_style  # noqa: F401  (applies the Times New Roman rcParams on import)

MODEL_COLORS = {
    "v8":     "#3a7fc1",  # blue
    "v26":    "#e07b39",  # orange
}

MODEL_COLORS_LIGHT = {
    "v8":     "#aec7e8",
    "v26":    "#f5c6a0",
}

# Pure-RGB primaries; hue encodes the leakage each split protocol allows:
# red = leakiest (image-level random split), green = clean
# (session-disjoint), blue = intermediate (cluster-disjoint).
SPLIT_COLORS = {
    "random":  "#ff0000",  # (255, 0, 0)
    "session": "#00ff00",  # (0, 255, 0)
    "cluster": "#0000ff",  # (0, 0, 255)
}
