"""Clusters the training/validation sessions by scene with DINOv3 (K=9).

Reads the first frame of each session (work/session_previews/manifest.csv,
written by export_session_first_frames), embeds it with a frozen DINOv3
ViT-B/16 (CLS token, L2-normalized), reduces to 32 dimensions with PCA and
runs K-means with K=9.

Outputs under work/scene_clustering/:
  embeddings.npy       one L2-normalized embedding per session
  cluster_labels.csv   session, source_key, split, cluster_K9
  intra_source.json    mean cosine between sessions of the same source video,
                       the baseline search_max_gap_split measures gaps from

Typical usage example:

    python -m cowpose.data.cluster_sessions_dinov3
"""
import argparse
import json

from cowpose import paths
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
import torch

MANIFEST = paths.PREVIEWS / "manifest.csv"
MODEL_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"
K = 9


def embed_dinov3(image_paths, device):
    """Returns (L2-normalized CLS embeddings, their norms before scaling)."""
    from transformers import AutoImageProcessor
    from transformers import AutoModel
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
    embeds = []
    with torch.inference_mode():
        for p in image_paths:
            inputs = processor(images=Image.open(p).convert("RGB"),
                               return_tensors="pt").to(device)
            cls = model(**inputs).last_hidden_state[:, 0, :]
            embeds.append(cls.squeeze(0).cpu().float().numpy())
    emb = np.stack(embeds)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.clip(norms, 1e-8, None), norms.squeeze(-1)


def intra_source_cosine(emb, source_keys):
    """Mean over source videos of the mean pairwise cosine of its sessions.

    Sources with a single session have no pair and are skipped.
    """
    sim = cosine_similarity(emb)
    keys = np.array(source_keys)
    per_source = []
    for src in sorted(set(source_keys)):
        idx = np.where(keys == src)[0]
        if len(idx) > 1:
            pairs = sim[np.ix_(idx, idx)]
            per_source.append(float(pairs[np.triu_indices_from(pairs, 1)]
                                    .mean()))
    return float(np.mean(per_source))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    df = pd.read_csv(MANIFEST)
    df["image_path"] = df["frame_file"].apply(lambda f: str(paths.ROOT / f))
    print(f"{len(df)} sessions, {df['source_video'].nunique()} source videos")

    emb, norms = embed_dinov3(df["image_path"].tolist(), args.device)
    x = PCA(n_components=32, random_state=1).fit_transform(emb)
    labels = KMeans(n_clusters=K, n_init=20, random_state=1).fit_predict(x)

    out = paths.SCENE
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", emb)
    pd.DataFrame({
        "session": df["session"],
        "source_key": df["source_video"],
        "split": df["split"],
        "embedding_norm": norms,
        "image_path": df["image_path"],
        f"cluster_K{K}": labels,
    }).to_csv(out / "cluster_labels.csv", index=False)
    intra = intra_source_cosine(emb, df["source_video"].tolist())
    (out / "intra_source.json").write_text(
        json.dumps({"mean_intra_source_cosine": intra}, indent=2))
    print(f"intra-source cosine baseline {intra:.4f}; outputs in {out}")


if __name__ == "__main__":
    main()
