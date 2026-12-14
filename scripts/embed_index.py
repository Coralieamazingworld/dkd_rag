"""Build the retrieval index for the DKD corpus.

Reads data/chunks.jsonl, encodes each chunk with a sentence embedding model
(BAAI/bge-small-en-v1.5 by default), and builds a FAISS index for
nearest-neighbour search.

Design notes:
- bge-small-en-v1.5: 33M params, 384 dims, English retrieval benchmarked;
  small enough to encode 3,309 chunks on a laptop CPU in a few minutes.
- Embeddings are L2-normalized and stored in an IndexFlatIP, so the inner
  product equals cosine similarity -- the metric bge was trained with.
- 3,309 vectors is tiny for FAISS: exact search (Flat) is both faster and
  more accurate than approximate indexes here, so no IVF/clustering.
- bge passages are encoded as-is; the query-side instruction prefix is
  added in search.py (that's the documented bge usage).

Input:  data/chunks.jsonl   (from chunk_corpus.py)
Output: data/index.faiss        FAISS index (row i <-> chunk_ids[i])
        data/index_meta.json     {model, dim, chunk_ids, count}

Usage:
    pip install -r requirements.txt
    python3 scripts/embed_index.py
"""
import argparse
import json
import time

MODEL = "BAAI/bge-small-en-v1.5"
BATCH = 64


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="data/chunks.jsonl")
    ap.add_argument("--index", default="data/index.faiss")
    ap.add_argument("--meta", default="data/index_meta.json")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--batch", type=int, default=BATCH)
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer
    import faiss
    import numpy as np

    chunks = [json.loads(line) for line in open(args.chunks, encoding="utf-8")]
    texts = [c["text"] for c in chunks]
    print(f"chunks: {len(chunks)}  model: {args.model}")

    # First run downloads the model weights (~130MB) from HuggingFace once,
    # then caches them under ~/.cache/huggingface.
    st = SentenceTransformer(args.model)
    print("device:", st.device, "(cuda = GPU, cpu = laptop, both work)")

    t0 = time.time()
    emb = st.encode(
        texts,
        batch_size=args.batch,
        normalize_embeddings=True,   # L2-normalize -> inner product = cosine
        show_progress_bar=True,
    )
    emb = np.asarray(emb, dtype=np.float32)
    print(f"encoded {emb.shape[0]} x {emb.shape[1]} in {time.time() - t0:.1f}s")

    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)   # exact search, cosine via normalized vecs
    index.add(emb)
    faiss.write_index(index, args.index)

    meta = {
        "model": args.model,
        "dim": dim,
        "count": len(chunks),
        "chunk_ids": [c["chunk_id"] for c in chunks],
    }
    with open(args.meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)

    print(f"saved: {args.index} ({len(chunks)} vectors, dim {dim})")
    print(f"saved: {args.meta}")


if __name__ == "__main__":
    main()
