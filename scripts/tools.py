"""Tools for the agent loop (step 8: simple tool-calling / agent flow).

Three tools, deliberately small and auditable -- no agent framework:

  - retrieve_local_corpus(query, k): hybrid + cross-encoder rerank over
    the local 2,866-abstract corpus (the measured best retriever).
  - search_pubmed(query, max_results): live NCBI E-utilities search for
    literature the local corpus does not cover (newer papers, drugs
    absent from the corpus). Results enter the passage pool with their
    real PMIDs, so citations stay program-attached and checkable.
  - calculate_statistics(operation, ...): deterministic arithmetic for
    derived quantities (percent reduction from a hazard ratio, absolute
    risk reduction, NNT). The generation benchmark's stable numeric
    residues included a derived percentage (34% = 1 - 0.66) the model
    kept dropping; arithmetic belongs to the program, not the model --
    the same capability-boundary split as structured citation.

Everything in this module except the two retrieval/search executors is
pure logic (schemas, parsing, arithmetic) and unit-tested in
tests/test_agent_units.py. The executors are injected by agent.py so
the loop can be tested with fakes.
"""
import json
import re

# --- tool schemas: what the model is told it can call -------------------

TOOL_SCHEMAS = [
    {
        "name": "retrieve_local_corpus",
        "description": (
            "Search the local corpus of 2,866 diabetic kidney disease "
            "abstracts (hybrid BM25+dense retrieval with cross-encoder "
            "reranking). Use first for questions the corpus likely covers."
        ),
        "parameters": {
            "query": "search query (string)",
            "k": "number of passages to return, 1-10 (integer, default 5)",
        },
    },
    {
        "name": "search_pubmed",
        "description": (
            "Search PubMed live for abstracts. Use when the local corpus "
            "does not cover the question (newer trials, drugs absent from "
            "the corpus) or local retrieval came back empty/insufficient."
        ),
        "parameters": {
            "query": "PubMed search query (string)",
            "max_results": "number of abstracts, 1-10 (integer, default 5)",
        },
    },
    {
        "name": "calculate_statistics",
        "description": (
            "Compute a derived quantity exactly instead of doing mental "
            "arithmetic. Operations: percent_reduction_from_ratio "
            "(needs ratio; a hazard ratio is a ratio, not a rate), "
            "absolute_risk_reduction and nnt (need event_rate_treatment, "
            "event_rate_control, and unit: 'proportion' for fixed-time "
            "absolute risks or 'per_1000_patient_years' for incidence "
            "rates -- a rate per 1000 patient-years is not a "
            "probability). NNT is computed ONLY from fixed-time "
            "absolute risks (unit='proportion'); from person-years "
            "rates it is refused -- report the rate difference "
            "(control - treatment) instead. Inputs must come from "
            "retrieved passages."
        ),
        "parameters": {
            "operation": "one of percent_reduction_from_ratio, "
                         "absolute_risk_reduction, nnt (string)",
            "ratio": "hazard/relative-risk ratio (number, for "
                     "percent_reduction_from_ratio)",
            "event_rate_treatment": "event rate in treatment arm (number)",
            "event_rate_control": "event rate in control arm (number)",
            "unit": "'proportion' or 'per_1000_patient_years' (string)",
        },
    },
]

TOOL_NAMES = {t["name"] for t in TOOL_SCHEMAS}


def tool_instructions():
    """Render the tool contract for the system prompt."""
    lines = [
        " You can call tools to gather evidence before answering. "
        "Reply with ONE JSON object and nothing else, either a tool call: "
        '{"tool": "<tool name>", "arguments": {...}} '
        "or your final answer in the structured format below. "
        "Call at most one tool per reply. Available tools:"
    ]
    for t in TOOL_SCHEMAS:
        params = "; ".join(f"{k}: {v}" for k, v in t["parameters"].items())
        lines.append(f" - {t['name']}: {t['description']} Parameters: {params}.")
    lines.append(
        " Strategy: your FIRST tool call must be retrieve_local_corpus, "
        "unless the question is clearly outside diabetic kidney disease. "
        "Search PubMed only if local passages do not cover the question. "
        "Never repeat a tool call with the same arguments. Any derived "
        "number (difference, percent reduction, NNT) MUST come from "
        "calculate_statistics -- never do arithmetic yourself in the "
        "final answer. When the passages you have gathered are sufficient, "
        "give the final answer. Passages are numbered continuously across "
        "tool results; evidence numbers refer to that numbering."
    )
    return "".join(lines)


# --- calculate_statistics: deterministic arithmetic ----------------------

def calculate_statistics(operation, ratio=None, event_rate_treatment=None,
                         event_rate_control=None, unit="proportion"):
    """Compute one derived quantity. Returns a dict with result + formula,
    or {"error": ...} for invalid input (fed back to the model verbatim,
    so it can correct itself).

    Statistic types are distinct and never silently mixed:
      - risk: probability of an event by a fixed time (proportion 0-1)
      - rate: events per person-time (e.g. per 1000 patient-years)
      - hazard ratio: a ratio of hazards, neither a risk nor a rate
    The unit must be declared and ranges are checked against it.

    Direction is always control - treatment, so a positive absolute
    risk reduction means the treatment lowered the event rate.

    NNT guardrail: NNT is computed ONLY from a fixed-time absolute
    risk difference (unit="proportion"). From person-years rates it
    is refused outright -- no automatic NNT, no patient-years
    substitute. Report the rate difference instead.
    """
    if operation == "percent_reduction_from_ratio":
        if not isinstance(ratio, (int, float)) or ratio <= 0:
            return {"error": "percent_reduction_from_ratio needs a positive "
                             "numeric ratio"}
        result = (1 - ratio) * 100
        return {
            "operation": operation,
            "result": round(result, 1),
            "unit": "percent",
            "formula": f"(1 - {ratio}) * 100 = {result:.1f}%",
        }
    if operation in ("absolute_risk_reduction", "nnt"):
        rates = (event_rate_treatment, event_rate_control)
        if not all(isinstance(r, (int, float)) for r in rates):
            return {"error": f"{operation} needs numeric "
                             "event_rate_treatment and event_rate_control"}
        if unit not in ("proportion", "per_1000_patient_years"):
            return {"error": "unit must be 'proportion' or "
                             "'per_1000_patient_years'"}
        if unit == "proportion" and not all(0 <= r <= 1 for r in rates):
            return {"error": "proportion rates must be between 0 and 1"}
        arr = event_rate_control - event_rate_treatment
        if operation == "absolute_risk_reduction":
            return {
                "operation": operation,
                "result": round(arr, 4) if unit == "proportion" else round(arr, 1),
                "unit": unit,
                "formula": (f"{event_rate_control} - {event_rate_treatment} "
                            f"= {arr:g} ({unit})"),
            }
        # nnt: patients treated for a fixed time to prevent one event.
        # Only from fixed-time absolute risks; person-years rates are
        # refused outright (see docstring).
        if unit == "per_1000_patient_years":
            return {"error": "NNT is only computed from a fixed-time "
                             "absolute risk difference. Rates per 1000 "
                             "patient-years do not support an NNT; "
                             "report the absolute rate difference "
                             "(control - treatment) instead."}
        if arr <= 0:
            return {"error": "NNT is undefined when the treatment risk is "
                             "not lower than the control risk"}
        result = 1 / arr
        return {
            "operation": operation,
            "result": round(result, 1),
            "unit": "patients",
            "formula": f"1 / {arr:g} = {result:.1f}",
        }
    return {"error": f"unknown operation: {operation}"}


# --- search_pubmed executor (live NCBI E-utilities) ----------------------

def search_pubmed(query, max_results=5):
    """Live PubMed search -> passage-shaped dicts {pmid, title, text}.

    Reuses fetch_pubmed's esearch/efetch (stdlib only, no API key).
    Network errors propagate to the agent loop, which reports them to
    the model as a tool error instead of crashing.
    """
    from fetch_pubmed import efetch_batch, esearch

    max_results = max(1, min(int(max_results), 10))
    pmids = esearch(query, max_results)
    if not pmids:
        return []
    return [
        {"pmid": p["pmid"], "title": p["title"], "text": p["abstract"]}
        for p in efetch_batch(pmids)
    ]


# --- tool-call parsing -----------------------------------------------------

def parse_tool_call(text):
    """Parse one model reply as a tool call.

    Returns ("tool", name, arguments) when the reply is a JSON object
    naming a known tool, ("final", None, None) when it is a JSON object
    without a tool key (the structured final answer -- validated
    separately by ask_mac.parse_structured), and None when no usable
    JSON object is present or the tool name is unknown.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    if "tool" not in data:
        return ("final", None, None)
    name = data.get("tool")
    if name not in TOOL_NAMES:
        return None
    args = data.get("arguments") or {}
    if not isinstance(args, dict):
        return None
    return ("tool", name, args)
