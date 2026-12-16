"""Score retrieval quality on the eval benchmark.

For each eval question we know the one paper that answers it (gold_pmid,
set when the question was created). Retrieval is scored by where the
first chunk from that paper lands in the ranked results:

    Hit@k   -- fraction of questions with a gold chunk in the top k
    MRR@10  -- mean of 1/rank of the first gold chunk (0 if outside top 10)

Scoring at the paper level (any chunk of the gold paper counts) matches
how the QA pipeline is judged end to end: a hit means the answering
passage was in the context the LLM received.

Retrievers compared (all return ranked chunk_ids; the harness maps them
to PMIDs for scoring):

    dense          bge-small embeddings + FAISS IndexFlatIP (the original
                   pipeline)
    hybrid         dense + BM25 fused with Reciprocal Rank Fusion (RRF).
                   BM25 catches exact lexical signals dense embeddings
                   blur: gene symbols, drug names, abbreviations, numbers.
    hybrid+rerank  the hybrid top-20 re-scored by a cross-encoder
                   (BAAI/bge-reranker-base), which reads question and
                   passage together and is much more precise per pair --
                   at the cost of scoring pairs one by one, so it only
                   ever re-ranks a shortlist, never the whole corpus.

Design notes:
- Tokenization for BM25 is a plain lowercase alphanumeric split. It is
  deliberately simple and explainable; biomedical text tokenizes well
  enough this way (symbols like "SGLT2" and "eGFR" survive as tokens).
- RRF needs no score calibration between the two retrievers (their
  score scales are incomparable); it fuses ranks, not scores, with the
  standard k=60 damping.
- Metrics and fusion are pure functions with no heavy imports, so they
  can be unit-checked without loading any model.

Inputs:
    data/eval_seed_credence.jsonl   hand-written, verified (always loaded)
    data/eval_questions.jsonl       generated questions; by default only
                                    rows with "verified": true are scored
                                    (pass --include-unverified to score all)

Usage (Mac, inside the project folder, .venv active):
    python3 -m pip install rank-bm25     # one-time, for the hybrid retriever
    python3 scripts/eval_retrieval.py
Output:
    data/eval_results.json + a comparison table on stdout
"""
import argparse
import json
import re

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
KS = (1, 5, 10)
RRF_K = 60        # standard reciprocal-rank-fusion damping constant
POOL = 50         # candidates each base retriever contributes to fusion
RERANK_DEPTH = 20  # hybrid results handed to the cross-encoder


# ---------- metrics + fusion (pure functions, no heavy imports) ----------

def rank_of_gold(ranked_pmids, gold_pmid):
    """1-based rank of the first result from the gold paper, or None."""
    for i, pmid in enumerate(ranked_pmids, 1):
        if pmid == gold_pmid:
            return i
    return None


def summarize(ranks):
    """ranks: list of rank-or-None per question -> metric dict."""
    n = len(ranks)
    if n == 0:
        return {"n": 0}
    out = {"n": n}
    for k in KS:
        out[f"hit@{k}"] = sum(1 for r in ranks if r is not None and r <= k) / n
    out["mrr@10"] = sum(1.0 / r for r in ranks if r is not None and r <= 10) / n
    return out


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """Lowercase alphanumeric tokens; keeps SGLT2, eGFR, HbA1c-style terms."""
    return _TOKEN_RE.findall(text.lower())


def rrf_fuse(rankings, k=RRF_K):
    """Reciprocal Rank Fusion over several ranked lists of chunk_ids.

    score(chunk) = sum over lists of 1 / (k + rank). Returns chunk_ids
    sorted by fused score, best first.
    """
    scores = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda cid: -scores[cid])


# ---------- retrievers (each returns ranked chunk_ids) ----------

def load_chunks(chunks_path):
    by_id = {}
    for line in open(chunks_path, encoding="utf-8"):
        c = json.loads(line)
        by_id[c["chunk_id"]] = c
    return by_id


class DenseRetriever:
    """bge-small embeddings + FAISS IndexFlatIP (the original pipeline)."""

    def __init__(self, index_path, meta_path):
        from sentence_transformers import SentenceTransformer
        import faiss

        self.meta = json.load(open(meta_path, encoding="utf-8"))
        self.index = faiss.read_index(index_path)
        self.model = SentenceTransformer(self.meta["model"])

    def rank(self, question, n):
        import numpy as np

        q = self.model.encode([QUERY_PREFIX + question], normalize_embeddings=True)
        q = np.asarray(q, dtype=np.float32)
        _, rows = self.index.search(q, n)
        return [self.meta["chunk_ids"][int(r)] for r in rows[0]]


class BM25Retriever:
    """Classic keyword retrieval over the chunk texts (rank_bm25)."""

    def __init__(self, by_id):
        from rank_bm25 import BM25Okapi

        self.chunk_ids = list(by_id.keys())
        corpus = [tokenize(by_id[cid]["text"]) for cid in self.chunk_ids]
        self.bm25 = BM25Okapi(corpus)

    def rank(self, question, n):
        scores = self.bm25.get_scores(tokenize(question))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [self.chunk_ids[i] for i in order[:n]]


class HybridRetriever:
    """Dense + BM25, fused by RRF over each retriever's top-POOL."""

    def __init__(self, dense, bm25, pool=POOL):
        self.dense = dense
        self.bm25 = bm25
        self.pool = pool

    def rank(self, question, n):
        fused = rrf_fuse([
            self.dense.rank(question, self.pool),
            self.bm25.rank(question, self.pool),
        ])
        return fused[:n]


def dedup_by_pmid(ranked_chunk_ids, by_id, n):
    """Keep at most one chunk per paper, highest-ranked first.

    Two chunks of the same paper in the top-k waste a slot that could
    carry a different source (observed 2026-12-15: CREDENCE occupied
    two of five slots). Pure function, unit-tested.
    """
    seen_pmids = set()
    kept = []
    for cid in ranked_chunk_ids:
        pmid = by_id[cid]["pmid"]
        if pmid in seen_pmids:
            continue
        seen_pmids.add(pmid)
        kept.append(cid)
        if len(kept) >= n:
            break
    return kept


class RerankRetriever:
    """Cross-encoder re-scoring of the hybrid shortlist."""

    def __init__(self, base, by_id, model_name):
        from sentence_transformers import CrossEncoder

        self.base = base
        self.by_id = by_id
        self.encoder = CrossEncoder(model_name)

    def rank(self, question, n):
        candidates = self.base.rank(question, RERANK_DEPTH)
        pairs = [(question, self.by_id[cid]["text"]) for cid in candidates]
        scores = self.encoder.predict(pairs)
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])
        ranked = [candidates[i] for i in order]
        return dedup_by_pmid(ranked, self.by_id, n)


RETRIEVER_NAMES = ["dense", "hybrid", "hybrid+rerank"]


def build_retrievers(args, by_id):
    dense = DenseRetriever(args.index, args.meta)
    bm25 = BM25Retriever(by_id)
    hybrid = HybridRetriever(dense, bm25)
    return {
        "dense": dense,
        "hybrid": hybrid,
        "hybrid+rerank": RerankRetriever(hybrid, by_id, args.reranker),
    }


# ---------- main ----------

def load_questions(seed_path, questions_path, include_unverified):
    rows = []
    for line in open(seed_path, encoding="utf-8"):
        rows.append(json.loads(line))
    skipped = 0
    try:
        for line in open(questions_path, encoding="utf-8"):
            row = json.loads(line)
            if include_unverified or row.get("verified"):
                rows.append(row)
            else:
                skipped += 1
    except FileNotFoundError:
        print(f"note: {questions_path} not found yet (run make_eval_questions.py)")
    return rows, skipped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-file", default="data/eval_seed_credence.jsonl")
    ap.add_argument("--questions", default="data/eval_questions.jsonl")
    ap.add_argument("--include-unverified", action="store_true",
                    help="also score generated questions not yet spot-checked")
    ap.add_argument("--chunks", default="data/chunks.jsonl")
    ap.add_argument("--index", default="data/index.faiss")
    ap.add_argument("--meta", default="data/index_meta.json")
    ap.add_argument("--reranker", default="BAAI/bge-reranker-base")
    ap.add_argument("--out", default="data/eval_results.json")
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    questions, skipped = load_questions(args.seed_file, args.questions,
                                        args.include_unverified)
    print(f"scoring {len(questions)} questions "
          f"({skipped} unverified generated questions excluded)")
    if not questions:
        print("nothing to score")
        return

    by_id = load_chunks(args.chunks)
    pmid_of = {cid: c["pmid"] for cid, c in by_id.items()}
    retrievers = build_retrievers(args, by_id)

    results = {}
    for name in RETRIEVER_NAMES:
        retriever = retrievers[name]
        ranks = []
        misses = []
        for row in questions:
            ranked_chunks = retriever.rank(row["question"], args.k)
            ranked_pmids = [pmid_of[cid] for cid in ranked_chunks]
            rank = rank_of_gold(ranked_pmids, row["gold_pmid"])
            ranks.append(rank)
            if rank is None:
                misses.append(row["qid"])
        metrics = summarize(ranks)
        results[name] = {"metrics": metrics, "ranks": ranks, "misses": misses}
        print(f"\n[{name}] n={metrics['n']}  "
              + "  ".join(f"Hit@{k}={metrics[f'hit@{k}']:.3f}" for k in KS)
              + f"  MRR@10={metrics['mrr@10']:.3f}")
        if misses:
            print(f"  misses (gold paper outside top {args.k}): {', '.join(misses)}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nsaved: {args.out}")


if __name__ == "__main__":
    main()
