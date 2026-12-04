"""Fig. 8: example first frames of the sessions in each DINOv3 cluster.

One row per K=9 cluster that mixes more than one source video, up to 8
sessions per row, each captioned with its source video. Cluster membership
is the frozen assignment in configs/splits/session_clusters_K9.csv; frames
come from work/session_previews/ (export_session_first_frames).

Typical usage example:

    python -m cowpose.figures.render_cluster_grids
"""
from cowpose import paths
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

K_COL = "cluster_K9"
OUT = paths.FIGURES / "cluster_grid_K9.png"


def plot_cluster_grid(df, out_path, max_clusters=12, ncols=8):
    """Draws one row of example frames per multi-source cluster.

    Args:
        df: One row per session with image_path, source_key and K_COL.
        out_path: Destination PNG path.
        max_clusters: Most rows to draw, largest clusters first.
        ncols: Frames per row.
    """
    stats = pd.DataFrame([
        {"cluster": c, "n_members": len(sub),
         "n_source_keys": sub["source_key"].nunique()}
        for c, sub in df.groupby(K_COL)])
    shown = stats[stats["n_source_keys"] > 1].sort_values(
        "n_members", ascending=False).head(max_clusters)
    to_show = shown["cluster"].tolist()
    fig, axes = plt.subplots(len(to_show), ncols,
                             figsize=(ncols * 1.8, len(to_show) * 1.4),
                             squeeze=False)
    for i, c in enumerate(to_show):
        sub = df[df[K_COL] == c].sort_values("source_key")
        for j in range(ncols):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(sub):
                row = sub.iloc[j]
                img = Image.open(row["image_path"]).convert("RGB")
                ax.imshow(img.resize((180, 100)))
                ax.set_title(f"{row['source_key']}", fontsize=6)
            if j == 0:
                ax.set_ylabel(
                    f"C{c}\nn={len(sub)} src={sub['source_key'].nunique()}",
                    fontsize=7, rotation=0, ha="right", va="center",
                    labelpad=25)
    fig.suptitle(
        f"Impure clusters at {K_COL}: {len(to_show)} shown of {len(shown)} "
        f"impure (total clusters={len(stats)})", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    previews = pd.read_csv(paths.PREVIEWS / "manifest.csv")
    previews["image_path"] = previews["frame_file"].apply(
        lambda f: str(paths.ROOT / f))
    clusters = pd.read_csv(paths.SPLITS / "session_clusters_K9.csv")
    df = previews.merge(clusters[["session", "source_key", K_COL]],
                        on="session", how="left")
    plot_cluster_grid(df, OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
