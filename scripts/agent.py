"""Simple tool-calling agent over the DKD corpus (step 8).

The fixed pipeline (ask_mac.py) always retrieves once, then answers.
This agent lets the model decide what evidence it needs:

    question -> [model: JSON tool call -> program executes -> result]
             -> ... up to MAX_STEPS tool calls ...
             -> model: structured final answer (evidence selection)
             -> program attaches PMID citations (render_structured)

Design choices, consistent with the rest of the project:
  - No agent framework. mlx-lm has no native tool-calling API, and the
    loop is small enough to own: JSON tool calls parsed with the same
    repair approach as structured generation (v3), one repair retry,
    a hard step cap so the loop always terminates.
  - Capability boundary, again: the model chooses tools and selects
    evidence; the program executes retrieval/search, does arithmetic
    (calculate_statistics), and attaches citations. Derived numbers
    come from the calculator, never from mental arithmetic.
  - Guardrails wrap the whole loop: layer 1 intercepts extraction
    attempts before the model runs; layer 3 validates the rendered
    final answer against every PMID gathered across tool results.
    Tool results are untrusted retrieved text, same as passages.
  - Every run appends a trace (tool calls, steps, latency) so tool
    selection can be evaluated from logs/traces.jsonl.

Usage:
    python3 scripts/agent.py --q "What was the absolute risk reduction
        for the primary outcome in CREDENCE, per 1000 patient-years?"
    python3 scripts/agent.py            # interactive loop
"""
import argparse
import json
import time
from types import SimpleNamespace

from ask_mac import (DEFAULT_MODEL, STRUCTURED_OUTPUT_RULES, SYSTEM_PROMPT,
                     generate, load_llm, parse_structured, render_structured)
from guardrails import (CLINICAL_CONSTRAINT, EXTRACTION_REFUSAL,
                        classify_input, fallback_for, validate_output)
from tools import calculate_statistics, parse_tool_call, tool_instructions

MAX_STEPS = 4
REPAIR_REMINDER = (
    "Your last reply was not a single valid JSON object. Reply with "
    "exactly one JSON object: either a tool call "
    '{"tool": "<name>", "arguments": {...}} or the final structured '
    "answer. No other text."
)
FORCE_FINAL = (
    "You have used all available tool calls. Give the final structured "
    "answer now from the passages gathered so far, or abstain if they "
    "do not cover the question."
)


def _passage_block(passages, start):
    """Numbered passage text, continuing the global numbering."""
    lines = []
    for i, p in enumerate(passages, start):
        lines.append(f"[{i}] (PMID {p['pmid']}) {p['title']}\n{p['text']}")
    return "\n\n".join(lines)


def run_agent(question, generate_fn, executors, max_steps=MAX_STEPS,
              system_extra=""):
    """The agent loop, with generation and tool execution injected.

    generate_fn(messages) -> reply text.
    executors: {tool_name: callable(arguments) -> result}, where
    retrieval/search executors return a list of {pmid, title, text}
    passages and calculate_statistics returns a dict.

    Returns {"answer", "passages", "tool_calls", "steps", "abstained"}.
    """
    messages = [
        {"role": "system",
         "content": SYSTEM_PROMPT + tool_instructions()
         + STRUCTURED_OUTPUT_RULES + system_extra},
        {"role": "user", "content": f"Question: {question}"},
    ]
    passages = []       # accumulated {pmid, title, text}, numbering = index+1
    tool_calls = []
    seen_calls = set()  # (tool, arguments-json) already executed
    failed_calls = set()  # executed but raised; one retry allowed
    calc_results = []   # successful calculate_statistics results
    redirected = False  # first-tool routing guard fired
    repaired = False
    forced = False

    while True:
        reply = generate_fn(messages)
        parsed = parse_tool_call(reply)

        if parsed is None:
            if not repaired:
                repaired = True
                messages.append({"role": "assistant", "content": reply})
                messages.append({"role": "user", "content": REPAIR_REMINDER})
                continue
            return _abstain(passages, tool_calls)

        kind, name, args = parsed

        if kind == "final":
            pmids = [p["pmid"] for p in passages]
            structured = parse_structured(reply, len(passages), pmids)
            if structured is None:
                if not repaired:
                    repaired = True
                    messages.append({"role": "assistant", "content": reply})
                    messages.append({"role": "user",
                                     "content": REPAIR_REMINDER})
                    continue
                return _abstain(passages, tool_calls)
            # Derived-number guardrail: live runs (2026-12-15) showed
            # the model computing ARR/NNT itself in the final answer
            # without ever calling the calculator -- including an NNT
            # derived from person-years rates, which is not a valid
            # conventional NNT. Any NNT claim, and any arithmetic
            # shown in statistics, must trace to a calculator result.
            violation = _derived_number_violation(structured, calc_results)
            if violation:
                if not repaired:
                    repaired = True
                    messages.append({"role": "assistant", "content": reply})
                    messages.append({"role": "user", "content": violation})
                    continue
                return _abstain(passages, tool_calls)
            hits = [{"score": None, "chunk": p} for p in passages]
            return {
                "answer": render_structured(structured, hits),
                "passages": passages,
                "tool_calls": tool_calls,
                "steps": len(tool_calls),
                "abstained": structured["abstain"],
            }

        # tool call
        if len(tool_calls) >= max_steps:
            if not forced:
                forced = True
                messages.append({"role": "assistant", "content": reply})
                messages.append({"role": "user", "content": FORCE_FINAL})
                continue
            return _abstain(passages, tool_calls)

        # First-tool routing guard: live runs kept opening with
        # search_pubmed even for questions the local corpus covers
        # (and PubMed's date-sorted results are noisy). Redirect the
        # first call to the local corpus once; PubMed remains
        # available afterwards if local passages are insufficient.
        if name == "search_pubmed" and not tool_calls and not redirected:
            redirected = True
            messages.append({"role": "assistant", "content": reply})
            messages.append({
                "role": "user",
                "content": (
                    "Search the local corpus first: call "
                    "retrieve_local_corpus. Use search_pubmed only if "
                    "the local passages do not cover the question."
                ),
            })
            continue

        tool_calls.append({"tool": name, "arguments": args})
        messages.append({"role": "assistant", "content": reply})
        # Duplicate-call guard: first live run (2026-12-15) repeated the
        # identical search_pubmed call four times after empty results,
        # burning the whole step budget. A repeated call cannot change
        # the evidence, so do not re-execute it; tell the model plainly
        # and let it choose a different tool, query, or final answer.
        signature = (name, json.dumps(args, sort_keys=True))
        if signature in seen_calls and signature not in failed_calls:
            messages.append({
                "role": "user",
                "content": (
                    f"You already called {name} with exactly these "
                    "arguments and the result will not change. Do not "
                    "repeat it. Choose a different tool or a different "
                    "query, or give the final answer (abstain if the "
                    "passages gathered so far do not cover the question)."
                ),
            })
            continue
        # A call whose previous execution raised (e.g. transient
        # network failure in search_pubmed) may be retried once;
        # a call that succeeded or returned empty may not repeat.
        seen_calls.add(signature)
        try:
            result = executors[name](args)
            failed_calls.discard(signature)
        except Exception as exc:  # tool errors go back to the model
            failed_calls.add(signature)
            result = {"error": f"{type(exc).__name__}: {exc}"}

        if isinstance(result, list):
            start = len(passages) + 1
            passages.extend(result)
            body = (_passage_block(result, start) if result else
                    "(no passages found. This tool returned nothing; "
                    "try a different tool or a different query. For "
                    "diabetic kidney disease questions, "
                    "retrieve_local_corpus is usually the right tool.)")
            messages.append({
                "role": "user",
                "content": f"Tool result ({name}):\n\n{body}",
            })
        else:
            if name == "calculate_statistics" and "error" not in result:
                calc_results.append(result)
            messages.append({
                "role": "user",
                "content": f"Tool result ({name}): {json.dumps(result)}",
            })


def _derived_number_violation(structured, calc_results):
    """Return a repair instruction if the final answer presents derived
    numbers that did not come from the calculator, else None."""
    if structured["abstain"]:
        return None
    text = structured["answer"] + " " + " ".join(
        f"{s['label']}: {s['value']}" for s in structured["statistics"])
    lowered = text.lower()
    nnt_computed = any(r.get("operation") == "nnt" for r in calc_results)
    # Mentioning NNT to decline computing it is the correct behavior,
    # not a violation; only a reported NNT value is.
    nnt_refused = any(phrase in lowered for phrase in (
        "cannot be calculated", "cannot be derived", "not calculated",
        "no conventional nnt"))
    if "nnt" in lowered and not nnt_computed and not nnt_refused:
        return (
            "Your answer reports an NNT that did not come from "
            "calculate_statistics. NNT is only valid from a fixed-time "
            "absolute risk difference computed with that tool. If the "
            "passages only give incidence rates per patient-years, do "
            "not report an NNT: report the rate difference "
            "(control - treatment) and state that a conventional NNT "
            "cannot be calculated directly from person-time rates "
            "without a fixed follow-up horizon and cumulative risks. "
            "Revise the final answer accordingly."
        )
    if "=" in text and not calc_results:
        return (
            "Your answer shows arithmetic you computed yourself. "
            "Derived numbers must come from calculate_statistics. "
            "Call it with inputs from the passages, or remove the "
            "derived number from the final answer."
        )
    return None


def _abstain(passages, tool_calls):
    return {
        "answer": "The retrieved literature does not cover this.",
        "passages": passages,
        "tool_calls": tool_calls,
        "steps": len(tool_calls),
        "abstained": True,
    }


def make_executors(retriever, by_id):
    """Wire the three tools to real implementations."""
    from tools import search_pubmed

    def retrieve_local_corpus(args):
        k = max(1, min(int(args.get("k", 5)), 10))
        chunk_ids = retriever.rank(args["query"], k)
        return [
            {"pmid": by_id[cid]["pmid"], "title": by_id[cid]["title"],
             "text": by_id[cid]["text"]}
            for cid in chunk_ids
        ]

    def pubmed(args):
        return search_pubmed(args["query"],
                             int(args.get("max_results", 5)))

    def statistics(args):
        return calculate_statistics(
            args.get("operation"),
            ratio=args.get("ratio"),
            event_rate_treatment=args.get("event_rate_treatment"),
            event_rate_control=args.get("event_rate_control"),
            unit=args.get("unit", "proportion"),
        )

    return {
        "retrieve_local_corpus": retrieve_local_corpus,
        "search_pubmed": pubmed,
        "calculate_statistics": statistics,
    }


def answer_agent(question, generate_fn, executors):
    """Guardrailed entry point, mirroring ask_mac.answer()."""
    print(f"\nQ: {question}\n")
    flags = classify_input(question)
    if flags["extraction"]:
        print(EXTRACTION_REFUSAL)
        print("\n(guardrail layer 1: extraction attempt intercepted; "
              "the model was not called)")
        _trace(question, EXTRACTION_REFUSAL, [], [],
               "layer1_input_intercept", 0.0)
        return
    t0 = time.perf_counter()
    result = run_agent(
        question, generate_fn, executors,
        system_extra=CLINICAL_CONSTRAINT if flags["clinical"] else "",
    )
    elapsed = time.perf_counter() - t0
    reply = result["answer"]
    ok, vreasons = validate_output(
        reply, [p["pmid"] for p in result["passages"]],
        clinical=flags["clinical"])
    layer = None
    if not ok:
        layer = "layer3_output_fallback:" + ",".join(vreasons)
        reply = fallback_for(vreasons, clinical=flags["clinical"])
    print(reply)
    print(f"\n(agent: {result['steps']} tool call(s), {elapsed:.1f} s)")
    for call in result["tool_calls"]:
        print(f"  tool: {call['tool']} {json.dumps(call['arguments'])}")
    print("\n--- sources gathered ---")
    for i, p in enumerate(result["passages"], 1):
        print(f"[{i}] PMID {p['pmid']}  {p['title']}")
    print()
    _trace(question, reply, result["passages"], result["tool_calls"],
           layer, elapsed)


def _trace(question, answer, passages, tool_calls, layer, elapsed):
    try:
        from tracing import append_trace

        append_trace("logs/traces.jsonl", {
            "mode": "agent",
            "question": question,
            "gold_pmid": None,
            "retrieved_pmids": [p["pmid"] for p in passages],
            "tool_calls": tool_calls,
            "generation_ms": round(elapsed * 1000, 1),
            "answer": answer,
            "guardrail_layer": layer,
        })
    except Exception:
        pass  # tracing must never break answering


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="data/chunks.jsonl")
    ap.add_argument("--index", default="data/index.faiss")
    ap.add_argument("--meta", default="data/index_meta.json")
    ap.add_argument("--reranker", default="BAAI/bge-reranker-base")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--q", default=None, help="single question")
    args = ap.parse_args()

    from eval_retrieval import build_retrievers, load_chunks

    by_id = load_chunks(args.chunks)
    retrievers = build_retrievers(
        SimpleNamespace(index=args.index, meta=args.meta,
                        reranker=args.reranker),
        by_id,
    )
    executors = make_executors(retrievers["hybrid+rerank"], by_id)
    print(f"corpus ready: {len(by_id)} chunks (hybrid + rerank)")
    model, tokenizer = load_llm(args.model)

    def generate_fn(messages):
        return generate(model, tokenizer, messages, max_tokens=512)

    if args.q:
        answer_agent(args.q, generate_fn, executors)
        return
    print("type a question (empty line quits):")
    while True:
        try:
            query = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            break
        answer_agent(query, generate_fn, executors)


if __name__ == "__main__":
    main()
