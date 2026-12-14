"""Chunk the PubMed corpus into retrieval-sized pieces.

Sentence-aware chunking: accumulate whole sentences up to ~TARGET_CHARS
(roughly 600 tokens at ~4 chars/token), carrying the last OVERLAP_SENTENCES
sentences into the next chunk so context isn't cut mid-thought.

Input:  data/corpus.jsonl   (from fetch_pubmed.py)
Output: data/chunks.jsonl   {chunk_id, pmid, title, chunk_idx, text}
        data/stats.json     corpus statistics

Usage:
    python3 scripts/chunk_corpus.py [--inp data/corpus.jsonl] [--out data/chunks.jsonl]
"""
import argparse
import json
import re
import statistics

TARGET_CHARS = 2400      # ~600 tokens
OVERLAP_SENTENCES = 2
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def chunk_text(text: str) -> list[str]:
    sentences = [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]
    chunks, current = [], []
    current_len = 0
    for sent in sentences:
        if current and current_len + len(sent) > TARGET_CHARS:
            chunks.append(" ".join(current))
            current = current[-OVERLAP_SENTENCES:] if OVERLAP_SENTENCES else []
            current_len = sum(len(s) for s in current)
        current.append(sent)
        current_len += len(sent)
    if current:
        chunks.append(" ".join(current))
    return chunks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/corpus.jsonl")
    ap.add_argument("--out", default="data/chunks.jsonl")
    ap.add_argument("--stats", default="data/stats.json")
    args = ap.parse_args()

    papers = [json.loads(line) for line in open(args.inp, encoding="utf-8")]
    all_chunks = []
    for p in papers:
        text = f"{p['title']}\n{p['abstract']}"
        for idx, chunk in enumerate(chunk_text(text)):
            all_chunks.append(
                {
                    "chunk_id": f"{p['pmid']}_{idx}",
                    "pmid": p["pmid"],
                    "title": p["title"],
                    "chunk_idx": idx,
                    "text": chunk,
                }
            )

    with open(args.out, "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    lengths = [len(c["text"]) for c in all_chunks]
    stats = {
        "papers": len(papers),
        "chunks": len(all_chunks),
        "chunks_per_paper_avg": round(len(all_chunks) / max(len(papers), 1), 2),
        "chunk_chars_mean": round(statistics.mean(lengths)) if lengths else 0,
        "chunk_chars_median": round(statistics.median(lengths)) if lengths else 0,
        "credence_in_corpus": any(p["pmid"] == "30990260" for p in papers),
        "year_range": [
            min((p["year"] for p in papers if p["year"]), default=""),
            max((p["year"] for p in papers if p["year"]), default=""),
        ],
    }
    with open(args.stats, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
