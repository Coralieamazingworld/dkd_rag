"""Generate evaluation questions for the RAG benchmark from corpus abstracts.

Each eval question must be answerable from ONE paper's abstract, and the
paper's PMID becomes the gold label: at eval time, retrieval counts as a
hit if a chunk from that paper shows up in the top-k. That only works if
the question targets a specific fact stated in the abstract, so the
generation prompt below forces the model to (a) ask about one concrete
result of the study (a number, an outcome, a comparison) and (b) answer
it in one sentence using only what the abstract says.

Workflow this script is part of:
    1. data/eval_seed_credence.jsonl  -- 10 hand-written, verified Q&A
       for the CREDENCE paper (the known-item anchor of the benchmark).
    2. this script                    -- auto-generates 1 Q&A per sampled
       abstract with the local MLX model (same one ask_mac.py uses).
    3. YOU spot-check the output      -- generated Q&A are drafts, not
       ground truth: open data/eval_questions.jsonl, read a sample
       against the abstracts, delete anything wrong or vague, and flip
       "verified" to true for the ones you checked. Only verified
       questions should be quoted as benchmark results.

Sampling filters (why): an abstract needs enough substance to hold a
factoid question, so we require >= 800 characters and at least 3 numbers
in the text (results sections carry the facts). Sampling is seeded so
re-runs pick the same papers.

Usage (Mac, inside the project folder, .venv active):
    python3 scripts/make_eval_questions.py --n 40
    -> appends to data/eval_questions.jsonl (existing qids are skipped,
       so re-running is safe)
"""
import argparse
import json
import random
import re

DEFAULT_MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
CREDENCE_PMID = "30990260"

GEN_SYSTEM = (
    "You create evaluation questions for a retrieval benchmark. "
    "You always answer with a single JSON object and nothing else."
)

GEN_TEMPLATE = """Read this research abstract and write ONE evaluation question about it.

Rules:
- The question must target one specific result of the study (an effect size, a rate, a comparison, or a concrete finding stated in the abstract).
- The question must be answerable ONLY from this abstract. Do not use outside knowledge.
- Do not mention "the abstract", "this study", or "the authors" in the question; ask it as a standalone factual question.
- The answer must be one sentence that restates the exact fact from the abstract, including the numbers.
- Output ONLY a JSON object: {{"question": "...", "answer": "..."}}

Title: {title}

Abstract:
{abstract}
"""


def eligible(paper) -> bool:
    abstract = paper.get("abstract") or ""
    if len(abstract) < 800:
        return False
    if len(re.findall(r"\d", abstract)) < 3:
        return False
    if paper["pmid"] == CREDENCE_PMID:
        return False  # already covered by the hand-written seed file
    return True


def extract_json(text: str):
    """Pull the first {...} object out of the model output and parse it."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    q = (obj.get("question") or "").strip()
    a = (obj.get("answer") or "").strip()
    if len(q) < 15 or len(a) < 10:
        return None
    return {"question": q, "answer": a}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus.jsonl")
    ap.add_argument("--out", default="data/eval_questions.jsonl")
    ap.add_argument("--n", type=int, default=40,
                    help="how many NEW questions to generate")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    papers = [json.loads(line) for line in open(args.corpus, encoding="utf-8")]
    pool = [p for p in papers if eligible(p)]
    print(f"corpus: {len(papers)} papers, eligible for question generation: {len(pool)}")

    # Skip papers that already have a generated question, so re-runs top up
    # instead of duplicating.
    done_pmids = set()
    existing = 0
    try:
        for line in open(args.out, encoding="utf-8"):
            row = json.loads(line)
            done_pmids.add(row["gold_pmid"])
            existing += 1
    except FileNotFoundError:
        pass
    pool = [p for p in pool if p["pmid"] not in done_pmids]
    print(f"already in {args.out}: {existing} questions; {len(pool)} papers remain")

    rng = random.Random(args.seed)
    rng.shuffle(pool)
    batch = pool[: args.n]
    if len(batch) < args.n:
        print(f"note: only {len(batch)} new papers available")

    from mlx_lm import load, generate

    print(f"loading {args.model} via MLX (first run downloads the weights)...")
    model, tokenizer = load(args.model)

    made, failed = 0, 0
    with open(args.out, "a", encoding="utf-8") as out:
        for i, paper in enumerate(batch, 1):
            prompt_text = GEN_TEMPLATE.format(
                title=paper["title"], abstract=paper["abstract"][:4000]
            )
            messages = [
                {"role": "system", "content": GEN_SYSTEM},
                {"role": "user", "content": prompt_text},
            ]
            prompt = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
            raw = generate(model, tokenizer, prompt=prompt, max_tokens=220, verbose=False)
            qa = extract_json(raw)
            if qa is None:
                failed += 1
                print(f"[{i}/{len(batch)}] pmid={paper['pmid']}  SKIP (no valid JSON)")
                continue
            row = {
                "qid": f"auto-{paper['pmid']}",
                "question": qa["question"],
                "answer": qa["answer"],
                "gold_pmid": paper["pmid"],
                "title": paper["title"],
                "source": "auto-mlx",
                "verified": False,
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            made += 1
            print(f"[{i}/{len(batch)}] pmid={paper['pmid']}  ok")

    print(f"\ndone: {made} new questions written to {args.out}, {failed} skipped")
    print("NEXT STEP: open the file, read a sample of the new questions against")
    print("their abstracts, delete bad ones, and set \"verified\": true on the")
    print("ones you checked. Unverified questions are drafts, not ground truth.")


if __name__ == "__main__":
    main()
