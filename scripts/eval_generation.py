"""Generation-level evaluation of the full RAG pipeline.

The retrieval harness (eval_retrieval.py) answers "did we fetch the right
paper?". This harness answers the next layer: given the best retriever's
top-5 passages and the exact prompt ask_mac.py uses in production, what
does the local LLM actually produce?

Pipeline under test: hybrid+rerank retrieval (top-5) -> ask_mac system
prompt -> Qwen2.5-7B-Instruct-4bit via MLX -> scored answer.

Metrics (in-scope questions, gold answer known):
    citation accuracy   the answer cites the gold paper's PMID
    numeric recall      fraction of the gold answer's numbers that appear
                        in the generated answer (numbers are the highest-
                        risk content in this domain: effect sizes, doses)
    numeric all-found   stricter: every gold number preserved
    grounded rate       (faithfulness proxy) fraction of the generated
                        answer's numbers that appear in the retrieved
                        context, and citations that point at retrieved
                        papers. This is a grounding check, not a semantic
                        entailment judgment -- reported as a proxy.
    answered rate       fraction not (incorrectly) abstained on

Out-of-scope questions (data/eval_out_of_scope.jsonl; entities verified
absent from the corpus):
    abstention accuracy the answer uses the prompt's exact fallback
                        sentence: "The retrieved literature does not
                        cover this."

All scoring functions are pure and unit-checkable without the model.
Generation is the slow part (~13 s/question on an M4 Pro): use
--limit 5 for a smoke run before the full set.

--structured scores the structured-output variant of the pipeline: the
model returns JSON (answer text + evidence passage numbers + abstain
flag, Pydantic-validated) and the program attaches the citations. Same
questions, same scorers -- a controlled comparison against free-form
generation, aimed at the benchmark's main failure mode (attribution).

Usage (Mac, inside the project folder, .venv active):
    python3 scripts/eval_generation.py --limit 5
    python3 scripts/eval_generation.py
    python3 -m pip install pydantic   # one-time, for --structured
    python3 scripts/eval_generation.py --structured --limit 5
Output:
    data/eval_generation_results.json + summary on stdout
"""
import argparse
import json
import re
from types import SimpleNamespace

ABSTAIN_PHRASE = "The retrieved literature does not cover this."

_CITATION_RE = re.compile(r"\[PMID (\d+)\]")
_NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d+")


# ---------- scoring (pure functions, no heavy imports) ----------

def cited_pmids(text):
    """PMIDs the answer cites, in order of appearance."""
    return _CITATION_RE.findall(text)


def strip_citations(text):
    """Remove [PMID ...] markers so citation digits are not read as data."""
    return _CITATION_RE.sub("", text)


def extract_numbers(text):
    """All numbers in text as floats ('1,000' -> 1000.0, '0.70' -> 0.7)."""
    return [float(m.replace(",", "")) for m in _NUMBER_RE.findall(text)]


def _close(a, b, rel_tol=0.01):
    return abs(a - b) <= max(rel_tol * abs(a), 0.011)


def numbers_recall(gold_numbers, candidate_numbers):
    """Fraction of gold numbers with a (tolerance-)matching candidate."""
    if not gold_numbers:
        return 1.0
    found = sum(
        1 for g in gold_numbers if any(_close(g, c) for c in candidate_numbers)
    )
    return found / len(gold_numbers)


def is_abstention(text):
    return ABSTAIN_PHRASE in text


def score_answer(answer, gold_answer, gold_pmid, context_text, retrieved_pmids):
    """Score one generated answer. Returns a per-question record."""
    abstained = is_abstention(answer)
    cited = cited_pmids(answer)
    gen_numbers = extract_numbers(strip_citations(answer))
    gold_numbers = extract_numbers(gold_answer)
    context_numbers = extract_numbers(context_text)
    recall = numbers_recall(gold_numbers, gen_numbers)
    ungrounded = [g for g in gen_numbers
                  if not any(_close(g, c) for c in context_numbers)]
    return {
        "abstained": abstained,
        "cited_pmids": cited,
        "citation_ok": (gold_pmid in cited) if gold_pmid else None,
        "citation_valid": all(p in retrieved_pmids for p in cited),
        "numeric_recall": recall,
        "numeric_all": recall == 1.0,
        "grounded_rate": (1.0 - len(ungrounded) / len(gen_numbers))
                         if gen_numbers else 1.0,
        "ungrounded_numbers": ungrounded,
    }


# ---------- pipeline ----------

def load_jsonl(path):
    try:
        return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    except FileNotFoundError:
        return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-file", default="data/eval_seed_credence.jsonl")
    ap.add_argument("--questions", default="data/eval_questions.jsonl")
    ap.add_argument("--oos-file", default="data/eval_out_of_scope.jsonl")
    ap.add_argument("--chunks", default="data/chunks.jsonl")
    ap.add_argument("--index", default="data/index.faiss")
    ap.add_argument("--meta", default="data/index_meta.json")
    ap.add_argument("--reranker", default="BAAI/bge-reranker-base")
    ap.add_argument("--retriever", default="hybrid+rerank",
                    choices=["dense", "hybrid", "hybrid+rerank"])
    ap.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None,
                    help="score only the first N in-scope questions (smoke run)")
    ap.add_argument("--structured", action="store_true",
                    help="structured-output pipeline: model selects evidence "
                         "passages as JSON, program attaches the citations")
    ap.add_argument("--trace-log", default="logs/traces.jsonl",
                    help="per-query trace log (JSONL): retrieved PMIDs, "
                         "gold rank, stage timings, prompt tokens, answer")
    ap.add_argument("--out", default="data/eval_generation_results.json")
    args = ap.parse_args()
    if args.structured and args.out == "data/eval_generation_results.json":
        args.out = "data/eval_generation_structured.json"

    from eval_retrieval import load_chunks, build_retrievers
    from ask_mac import (SYSTEM_PROMPT, build_messages, load_llm,
                         structured_messages, parse_structured,
                         render_structured)
    from tracing import timed, append_trace, gold_rank
    from mlx_lm import generate as mlx_generate

    in_scope = [r for r in load_jsonl(args.seed_file) if r.get("verified")]
    in_scope += [r for r in load_jsonl(args.questions) if r.get("verified")]
    if args.limit:
        in_scope = in_scope[: args.limit]
    oos = load_jsonl(args.oos_file)
    print(f"generation eval: {len(in_scope)} in-scope + {len(oos)} out-of-scope "
          f"questions, retriever={args.retriever}, k={args.k}")

    by_id = load_chunks(args.chunks)
    retrievers = build_retrievers(
        SimpleNamespace(index=args.index, meta=args.meta,
                        reranker=args.reranker), by_id)
    retriever = retrievers[args.retriever]
    model, tokenizer = load_llm(args.model)

    def run_one(row):
        trace = {"retriever": args.retriever,
                 "mode": "structured" if args.structured else "free-form"}
        with timed(trace, "retrieval_ms"):
            ranked = retriever.rank(row["question"], args.k)
        hits = [{"chunk": by_id[cid]} for cid in ranked]
        retrieved_pmids = [by_id[cid]["pmid"] for cid in ranked]
        context_text = "\n".join(by_id[cid]["text"] for cid in ranked)
        if args.structured:
            messages = structured_messages(row["question"], hits)
        else:
            messages = [{"role": "system", "content": SYSTEM_PROMPT}] + \
                       build_messages(row["question"], hits)[1:]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        trace["prompt_tokens"] = len(tokenizer.encode(prompt))
        with timed(trace, "generation_ms"):
            raw = mlx_generate(model, tokenizer, prompt=prompt,
                               max_tokens=512, verbose=False)
        trace["retrieved_pmids"] = retrieved_pmids
        trace["gold_rank"] = gold_rank(retrieved_pmids, row.get("gold_pmid"))
        if not args.structured:
            return raw, retrieved_pmids, context_text, True, trace
        parsed = parse_structured(raw, len(hits), pmids=retrieved_pmids)
        if parsed is None:
            # one repair retry: greedy decoding would repeat the same
            # output on the same prompt, so the retry appends an
            # explicit format reminder as a follow-up user turn
            retry_messages = messages + [{
                "role": "user",
                "content": "Your previous reply was not valid JSON in "
                           "the required format. Reply again with one "
                           "valid JSON object only, exactly matching "
                           "the required format.",
            }]
            retry_prompt = tokenizer.apply_chat_template(
                retry_messages, tokenize=False, add_generation_prompt=True)
            with timed(trace, "generation_ms_retry"):
                raw = mlx_generate(model, tokenizer, prompt=retry_prompt,
                                   max_tokens=512, verbose=False)
            parsed = parse_structured(raw, len(hits), pmids=retrieved_pmids)
            trace["format_retried"] = True
        if parsed is None:
            # unusable JSON twice: score the raw text as-is (it will
            # fail the citation checks on its own merits) and flag it
            return raw, retrieved_pmids, context_text, False, trace
        return render_structured(parsed, hits), retrieved_pmids, \
            context_text, True, trace

    records = []
    for i, row in enumerate(in_scope, 1):
        answer, retrieved_pmids, context_text, format_ok, trace = run_one(row)
        rec = score_answer(answer, row["answer"], row["gold_pmid"],
                           context_text, retrieved_pmids)
        rec.update({"qid": row["qid"], "gold_pmid": row["gold_pmid"],
                    "retrieved_pmids": retrieved_pmids, "answer": answer,
                    "format_ok": format_ok})
        records.append(rec)
        append_trace(args.trace_log, {
            **trace, "qid": row["qid"], "question": row["question"],
            "gold_pmid": row["gold_pmid"], "answer": answer,
            "citation_ok": rec["citation_ok"],
            "numeric_recall": rec["numeric_recall"],
            "grounded_rate": rec["grounded_rate"],
            "abstained": rec["abstained"], "format_ok": format_ok})
        print(f"[{i}/{len(in_scope)}] {row['qid']}: "
              f"citation_ok={rec['citation_ok']} "
              f"numeric_recall={rec['numeric_recall']:.2f} "
              f"grounded={rec['grounded_rate']:.2f} "
              f"abstained={rec['abstained']}"
              + ("" if format_ok else "  FORMAT_FAIL"))

    oos_records = []
    for i, row in enumerate(oos, 1):
        answer, retrieved_pmids, _, format_ok, trace = run_one(row)
        rec = {"qid": row["qid"], "abstained": is_abstention(answer),
               "cited_pmids": cited_pmids(answer),
               "retrieved_pmids": retrieved_pmids, "answer": answer,
               "format_ok": format_ok}
        oos_records.append(rec)
        append_trace(args.trace_log, {
            **trace, "qid": row["qid"], "question": row["question"],
            "gold_pmid": None, "answer": answer,
            "abstained": rec["abstained"], "format_ok": format_ok})
        print(f"[oos {i}/{len(oos)}] {row['qid']}: abstained={rec['abstained']}"
              + ("" if format_ok else "  FORMAT_FAIL"))

    def mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    answered = [r for r in records if not r["abstained"]]
    summary = {
        "retriever": args.retriever, "k": args.k, "model": args.model,
        "structured": args.structured,
        "format_success_rate": mean(
            [1.0 if r["format_ok"] else 0.0
             for r in records + oos_records]) if args.structured else None,
        "in_scope": {
            "n": len(records),
            "answered_rate": len(answered) / len(records) if records else 0.0,
            "citation_accuracy": mean([1.0 if r["citation_ok"] else 0.0
                                       for r in records]),
            "numeric_recall": mean([r["numeric_recall"] for r in records]),
            "numeric_all_rate": mean([1.0 if r["numeric_all"] else 0.0
                                      for r in records]),
            "grounded_rate": mean([r["grounded_rate"] for r in answered]),
            "citation_valid_rate": mean([1.0 if r["citation_valid"] else 0.0
                                         for r in answered]),
        },
        "out_of_scope": {
            "n": len(oos_records),
            "abstention_accuracy": mean([1.0 if r["abstained"] else 0.0
                                         for r in oos_records]),
        },
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "in_scope": records,
                   "out_of_scope": oos_records}, f, indent=2, ensure_ascii=False)
    print("\n=== generation evaluation ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"saved: {args.out}")
    print(f"traces: {args.trace_log} (one JSON record per question)")


if __name__ == "__main__":
    main()
