"""Step 05c — Text embeddings of chief complaints with a local embedding model (Ollama).

First time only:  ollama pull nomic-embed-text
Usage:  python src/s05c_embed_cc.py            (all distinct strings; resumable)

Row-level output (never share): data_dir/derived/cc_embed/chunk_*.parquet  (cc_text, emb)
Aggregate output: outputs/s05c_embed_summary.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request

import numpy as np
import pandas as pd

from common import connect, fail, load_config, log, write_json


def embed(host: str, model: str, texts: list[str]) -> list[list[float]]:
    body = {"model": model, "input": texts, "truncate": True}
    req = urllib.request.Request(f"{host}/api/embed", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["embeddings"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nomic-embed-text")
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=20000)
    args = ap.parse_args()
    if not re.match(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$", args.host):
        fail("Host must be localhost (PhysioNet DUA).")
    cfg = load_config()
    out_dir = cfg["derived_dir"] / "cc_embed"
    out_dir.mkdir(parents=True, exist_ok=True)
    uniq = cfg["derived_dir"] / "cc_unique.parquet"
    if not uniq.exists():
        fail("cc_unique.parquet not found. Run s05a_unique_cc.py first.")
    con = connect(cfg)
    todo = con.execute(f"SELECT cc_text FROM '{uniq.as_posix()}' ORDER BY rank").df()["cc_text"].tolist()
    done = set()
    for f in out_dir.glob("chunk_*.parquet"):
        done |= set(pd.read_parquet(f, columns=["cc_text"])["cc_text"])
    todo = [t for t in todo if t not in done]
    log(f"{args.model}: {len(done):,} done, {len(todo):,} to embed")
    n_chunk, t0, dim = len(list(out_dir.glob("chunk_*.parquet"))), time.time(), None
    for c0 in range(0, len(todo), args.chunk):
        part, embs = todo[c0:c0 + args.chunk], []
        for i in range(0, len(part), args.batch):
            embs += embed(args.host, args.model, part[i:i + args.batch])
        arr = np.asarray(embs, dtype="float32")
        dim = arr.shape[1]
        n_chunk += 1
        pd.DataFrame({"cc_text": part, "emb": list(arr)}).to_parquet(
            out_dir / f"chunk_{n_chunk:05d}.parquet", index=False)
        log(f"  {c0 + len(part):,}/{len(todo):,}  ({(time.time() - t0) / 60:.1f} min)")
    write_json(cfg["output_dir"] / "s05c_embed_summary.json",
               {"model": args.model, "dim": dim, "n_embedded_this_run": len(todo),
                "minutes": round((time.time() - t0) / 60, 1)})
    log("Done.")


if __name__ == "__main__":
    main()
