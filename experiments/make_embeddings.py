"""Turn the dummy texts into MiniLM embeddings and save them. Nothing else.

This is the one script allowed to run outside Claude Code's sandbox, because
PyTorch crashes inside it. It imports no project code. It reads
experiments/embeddings/texts.json and writes vectors.npz next to it. Every
cache and temporary file stays inside the project folder. The network is used
only if the model has not been downloaded yet.

    .venv/bin/python experiments/make_embeddings.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
CACHE = PROJECT / ".cache"
FOLDER = PROJECT / "experiments" / "embeddings"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def confine_to_project() -> None:
    """Point every cache at the project folder, before the libraries load."""
    (CACHE / "tmp").mkdir(parents=True, exist_ok=True)
    os.environ.update(
        HF_HOME=str(CACHE / "huggingface"),
        TORCH_HOME=str(CACHE / "torch"),
        XDG_CACHE_HOME=str(CACHE),
        TMPDIR=str(CACHE / "tmp"),
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    )
    downloaded = CACHE / "huggingface" / "hub" / f"models--{MODEL.replace('/', '--')}"
    if downloaded.is_dir():
        os.environ["HF_HUB_OFFLINE"] = "1"


def main() -> None:
    confine_to_project()
    import numpy as np
    from sentence_transformers import SentenceTransformer

    texts = json.loads((FOLDER / "texts.json").read_text(encoding="utf-8"))
    model = SentenceTransformer(MODEL, device="cpu")
    vectors = model.encode(
        texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )
    np.savez_compressed(
        FOLDER / "vectors.npz",
        texts=np.array(texts),
        vectors=np.asarray(vectors, dtype=np.float32),
    )
    print(f"saved {len(texts)} embeddings to {FOLDER / 'vectors.npz'}")


if __name__ == "__main__":
    main()
