"""Per-query trace logging (lightweight observability).

Every answered question appends one JSON object to a JSONL log:

    ts, mode, question, gold_pmid, retriever,
    retrieved_pmids   (in rank order -- what actually entered the prompt)
    gold_rank         (1-based position of the gold paper, or null)
    retrieval_ms, generation_ms, prompt_tokens,
    answer, plus whatever scoring fields the caller adds

That record is what production debugging needs: when an answer is
wrong, the trace separates the three places it can break --

    gold_rank is null        retrieval never surfaced the paper
    gold_rank set, bad cite  the paper was in the prompt, the model
                             (or its evidence selection) picked another
    gold cited, bad numbers  generation dropped or altered the content

Deliberately dependency-free (stdlib JSONL): the same records can be
shipped to Langfuse / Phoenix / OpenTelemetry later without changing
the call sites.
"""
import json
import os
import time
from contextlib import contextmanager


@contextmanager
def timed(record, key):
    """Record wall-clock milliseconds for the wrapped block.

        with timed(rec, "retrieval_ms"):
            hits = retrieve(...)
    """
    t0 = time.perf_counter()
    try:
        yield
    finally:
        record[key] = round((time.perf_counter() - t0) * 1000, 1)


def append_trace(path, record):
    """Append one trace record (dict) as a JSON line, creating the
    log's directory on first use. Adds an ISO timestamp if absent."""
    record.setdefault(
        "ts", time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()))
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def gold_rank(retrieved_pmids, gold_pmid):
    """1-based rank of the gold paper in the retrieved list, or None."""
    if gold_pmid is None:
        return None
    for i, pmid in enumerate(retrieved_pmids, 1):
        if pmid == gold_pmid:
            return i
    return None
