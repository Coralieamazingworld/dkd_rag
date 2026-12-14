"""Interactive demo for the retrieval index.

Loads data/index.faiss + data/chunks.jsonl and answers a query with the
top-k most similar chunks, showing where each hit came from
(title + PMID + chunk_id) -- the citation trail the QA scripts
use.

bge usage note: queries get the instruction prefix
"Represent this sentence for searching relevant passages: "
(passages were encoded without it in embed_index.py).

Usage:
    python3 scripts/search.py                          # interactive loop
    python3 scripts/search.py --q "SGLT2 renal outcomes" --k 5
"""
import argparse
import json

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load(chunks_path, index_path, meta_path):
    from sentence_transformers import SentenceTransformer
    import faiss

    meta = json.load(open(meta_path, encoding="utf-8"))
    by_id = {}
    for line in open(chunks_path, encoding="utf-8"):
        c = json.loads(line)
        by_id[c["chunk_id"]] = c
    index = faiss.read_index(index_path)
    model = SentenceTransformer(meta["model"])
    return model, index, meta, by_id


def ask(model, index, meta, by_id, query, k):
    import numpy as np

    q = model.encode([QUERY_PREFIX + query], normalize_embeddings=True)
    q = np.asarray(q, dtype=np.float32)
    scores, rows = index.search(q, k)
    print(f"\nquery: {query}\n")
    for rank, (s, r) in enumerate(zip(scores[0], rows[0]), 1):
        cid = meta["chunk_ids"][int(r)]
        c = by_id[cid]
        snippet = c["text"][:300].replace("\n", " ")
        print(f"[{rank}] score={s:.3f}  {c['title']}")
        print(f"     pmid={c['pmid']}  chunk_id={cid}")
        print(f"     {snippet}...\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="data/chunks.jsonl")
    ap.add_argument("--index", default="data/index.faiss")
    ap.add_argument("--meta", default="data/index_meta.json")
    ap.add_argument("--q", default=None, help="single query (skip interactive loop)")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    model, index, meta, by_id = load(args.chunks, args.index, args.meta)
    print(f"index ready: {meta['count']} chunks, model {meta['model']}")

    if args.q:
        ask(model, index, meta, by_id, args.q, args.k)
        return

    print("type a question (empty line quits):")
    while True:
        try:
            query = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            break
        ask(model, index, meta, by_id, query, args.k)


if __name__ == "__main__":
    main()
