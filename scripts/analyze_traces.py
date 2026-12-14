"""Failure analysis over a generation-eval run and its traces.

Reads the structured run's results file (per-question answers and
scores) plus the trace log (stage timings), and attributes every
remaining failure to the layer that produced it:

  citation failures
    gold_not_in_context   the gold paper never entered the prompt
                          (retrieval/ranking problem)
    gold_not_selected     the gold paper was in the prompt but the
                          model's evidence selection skipped it
                          (selection problem -- the structured-mode
                          residue of the old attribution problem)

  numeric incompleteness (numeric_all = false)
    For each missing gold number: does it appear in the gold paper's
    abstract at all? If yes, the information was retrievable and the
    generation dropped it (completeness problem). If no, the gold
    answer drew on a part of the paper the abstract does not carry
    (benchmark/context artifact, not a model failure).

  trace aggregates
    mean retrieval / generation latency and prompt tokens for the
    structured records -- the seed data for a latency benchmark.

Usage (Mac, inside the project folder):
    python3 scripts/analyze_traces.py
    python3 scripts/analyze_traces.py --results data/eval_generation_results.json
Output:
    data/failure_analysis.json + a readable report on stdout
"""
import argparse
import json
import statistics
import sys

sys.path.insert(0, "scripts")


# ---------- pure analysis functions ----------

def classify_citation_failure(rec):
    """rec: one in-scope record from a generation-eval results file."""
    if rec["gold_pmid"] not in rec["retrieved_pmids"]:
        return "gold_not_in_context"
    return "gold_not_selected"


def missing_numbers(gold_answer, gen_answer):
    """Gold-answer numbers with no tolerance-match in the generated
    answer (citations stripped first, as in the scorer)."""
    from eval_generation import extract_numbers, strip_citations, _close

    gold = extract_numbers(gold_answer)
    gen = extract_numbers(strip_citations(gen_answer))
    return [g for g in gold if not any(_close(g, c) for c in gen)]


def number_in_text(number, text):
    from eval_generation import extract_numbers, _close

    return any(_close(number, c) for c in extract_numbers(text))


# ---------- main ----------

def load_jsonl(path):
    try:
        return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    except FileNotFoundError:
        return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="data/eval_generation_structured.json")
    ap.add_argument("--traces", default="logs/traces.jsonl")
    ap.add_argument("--seed-file", default="data/eval_seed_credence.jsonl")
    ap.add_argument("--questions", default="data/eval_questions.jsonl")
    ap.add_argument("--corpus", default="data/corpus.jsonl")
    ap.add_argument("--out", default="data/failure_analysis.json")
    args = ap.parse_args()

    results = json.load(open(args.results, encoding="utf-8"))
    records = results["in_scope"]
    gold_answers = {}
    for path in (args.seed_file, args.questions):
        for row in load_jsonl(path):
            gold_answers[row["qid"]] = row["answer"]
    abstracts = {}
    for line in open(args.corpus, encoding="utf-8"):
        p = json.loads(line)
        abstracts[p["pmid"]] = p["abstract"]

    citation_failures = []
    numeric_failures = []
    for rec in records:
        if not rec["citation_ok"]:
            citation_failures.append({
                "qid": rec["qid"], "gold_pmid": rec["gold_pmid"],
                "class": classify_citation_failure(rec),
                "gold_rank": (rec["retrieved_pmids"].index(rec["gold_pmid"]) + 1)
                             if rec["gold_pmid"] in rec["retrieved_pmids"] else None,
                "cited_pmids": rec["cited_pmids"],
                "retrieved_pmids": rec["retrieved_pmids"],
            })
        if not rec["numeric_all"]:
            missing = missing_numbers(gold_answers[rec["qid"]], rec["answer"])
            abstract = abstracts.get(rec["gold_pmid"], "")
            numeric_failures.append({
                "qid": rec["qid"], "gold_pmid": rec["gold_pmid"],
                "missing": missing,
                "missing_in_gold_abstract": [
                    m for m in missing if number_in_text(m, abstract)],
                "missing_not_in_abstract": [
                    m for m in missing if not number_in_text(m, abstract)],
            })

    traces = [t for t in load_jsonl(args.traces)
              if t.get("mode") == "structured"]
    timing = {}
    for key in ("retrieval_ms", "generation_ms", "prompt_tokens"):
        vals = [t[key] for t in traces if key in t]
        if vals:
            timing[key] = {"mean": round(statistics.mean(vals), 1),
                           "max": max(vals), "n": len(vals)}

    total_missing = sum(len(f["missing"]) for f in numeric_failures)
    total_in_abstract = sum(len(f["missing_in_gold_abstract"])
                            for f in numeric_failures)
    report = {
        "results_file": args.results,
        "citation_failures": citation_failures,
        "numeric_failures": numeric_failures,
        "numeric_totals": {
            "questions_incomplete": len(numeric_failures),
            "numbers_missing": total_missing,
            "missing_but_in_gold_abstract": total_in_abstract,
            "missing_not_in_abstract": total_missing - total_in_abstract,
        },
        "trace_timing": timing,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"=== failure analysis: {args.results} ===\n")
    print(f"CITATION FAILURES: {len(citation_failures)}")
    for f_ in citation_failures:
        print(f"  {f_['qid']}: {f_['class']} "
              f"(gold rank in context: {f_['gold_rank']}, cited: {f_['cited_pmids']})")
    print(f"\nNUMERIC INCOMPLETENESS: {len(numeric_failures)} questions, "
          f"{total_missing} numbers missing")
    for f_ in numeric_failures:
        print(f"  {f_['qid']}: missing {f_['missing']} "
              f"(in gold abstract: {f_['missing_in_gold_abstract']}, "
              f"not in abstract: {f_['missing_not_in_abstract']})")
    print(f"  -> {total_in_abstract} of {total_missing} missing numbers were "
          f"in the gold abstract (generation dropped them); "
          f"{total_missing - total_in_abstract} are not in the abstract at all")
    print(f"\nTRACE TIMING (structured, n={timing.get('retrieval_ms', {}).get('n', 0)}):")
    for key, v in timing.items():
        print(f"  {key}: mean {v['mean']}, max {v['max']}")
    print(f"\nsaved: {args.out}")


if __name__ == "__main__":
    main()
