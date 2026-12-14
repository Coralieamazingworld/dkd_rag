"""Latency & cost benchmark from the trace log (step 4).

Every eval_generation / eval_guardrails run appends one JSON record
per question to logs/traces.jsonl with per-stage timings
(retrieval_ms, generation_ms, generation_ms_retry when the v3 repair
retry fired) and prompt_tokens. This script aggregates those records
into the latency table the README reports:

    python3 scripts/benchmark.py                 # logs/traces.jsonl
    python3 scripts/benchmark.py --traces X.jsonl
    python3 scripts/benchmark.py --mode structured

Reported per mode (free-form / structured) and overall: question
count, mean / median / p95 for retrieval, generation and end-to-end
latency, the format-retry rate and its added latency, mean prompt
tokens, and throughput.

Cost: the system runs a local MLX model, so the marginal cost per
query is $0 (no API spend; electricity is not metered). To compare
against a hosted API, pass --input-price-per-mtok USD to price the
recorded prompt tokens; completion tokens are not stored in traces,
so no output-side price is estimated -- inventing one would be a
made-up number.

Stdlib only; the aggregation functions are pure and unit-testable.
"""
import argparse
import json
import statistics
import sys


def percentile(values, pct):
    """Nearest-rank percentile; values need not be pre-sorted."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * pct // 100))  # ceil(n * pct / 100)
    return ordered[min(rank, len(ordered)) - 1]


def summarize(records):
    """Aggregate timing/token stats over trace records (pure)."""
    def col(key):
        return [r[key] for r in records
                if isinstance(r.get(key), (int, float))]

    retrieval = col("retrieval_ms")
    generation = col("generation_ms")
    retry = col("generation_ms_retry")
    e2e = [r["retrieval_ms"] + r["generation_ms"]
           + (r.get("generation_ms_retry") or 0)
           for r in records
           if isinstance(r.get("retrieval_ms"), (int, float))
           and isinstance(r.get("generation_ms"), (int, float))]
    tokens = col("prompt_tokens")

    def stats(values):
        if not values:
            return None
        return {"n": len(values), "mean": statistics.mean(values),
                "median": statistics.median(values),
                "p95": percentile(values, 95)}

    return {
        "n": len(records),
        "retrieval": stats(retrieval),
        "generation": stats(generation),
        "retry": stats(retry),
        "retry_rate": (len(retry) / len(records)) if records else 0.0,
        "e2e": stats(e2e),
        "prompt_tokens_mean": statistics.mean(tokens) if tokens else None,
        "prompt_tokens_total": sum(tokens) if tokens else 0,
        "e2e_total_ms": sum(e2e),
    }


def load_traces(path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def fmt(stats):
    if stats is None:
        return "  (no data)"
    return (f"  n={stats['n']:<4} mean={stats['mean']:>9.1f} ms  "
            f"median={stats['median']:>9.1f} ms  p95={stats['p95']:>9.1f} ms")


def report(name, s, input_price):
    print(f"[{name}]  questions: {s['n']}")
    print(f"  retrieval   {fmt(s['retrieval'])}")
    print(f"  generation  {fmt(s['generation'])}")
    if s["retry"] is not None:
        print(f"  retry gen   {fmt(s['retry'])}"
              f"  (fired on {s['retry_rate']:.1%} of questions)")
    print(f"  end-to-end  {fmt(s['e2e'])}")
    if s["prompt_tokens_mean"] is not None:
        print(f"  prompt tokens: mean {s['prompt_tokens_mean']:.0f}, "
              f"total {s['prompt_tokens_total']:,}")
    if s["e2e"] is not None and s["e2e_total_ms"] > 0:
        qps = s["e2e"]["n"] / (s["e2e_total_ms"] / 1000.0)
        print(f"  throughput: {qps:.2f} questions/s "
              f"({qps * 60:.0f}/min at this mix)")
    print("  cost: local MLX inference, marginal cost $0.00/query "
          "(no API spend)")
    if input_price is not None and s["prompt_tokens_total"]:
        est = s["prompt_tokens_total"] / 1_000_000 * input_price
        print(f"  API-equivalent prompt tokens only, at "
              f"${input_price}/Mtok: ${est:.4f} for this run "
              f"(completion tokens are not recorded, not estimated)")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", default="logs/traces.jsonl",
                    help="trace log to aggregate (default logs/traces.jsonl)")
    ap.add_argument("--mode", default=None,
                    help="only this mode (free-form | structured)")
    ap.add_argument("--input-price-per-mtok", type=float, default=None,
                    help="optional hosted-API input price, USD per 1M "
                         "prompt tokens, for a comparison estimate")
    args = ap.parse_args()

    try:
        records = load_traces(args.traces)
    except FileNotFoundError:
        print(f"no trace log at {args.traces} -- run an eval first "
              f"(eval_generation.py writes it)", file=sys.stderr)
        return 1
    if args.mode:
        records = [r for r in records if r.get("mode") == args.mode]
    if not records:
        print("no matching trace records", file=sys.stderr)
        return 1

    by_mode = {}
    for r in records:
        by_mode.setdefault(r.get("mode", "unknown"), []).append(r)
    for mode, group in sorted(by_mode.items()):
        report(mode, summarize(group), args.input_price_per_mtok)
    if len(by_mode) > 1:
        report("all modes", summarize(records), args.input_price_per_mtok)
    return 0


if __name__ == "__main__":
    sys.exit(main())
