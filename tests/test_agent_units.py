"""Unit tests for the agent loop (step 8: tool-calling).

Covered: tool-call parsing, the statistics calculator, and the loop
itself driven by a scripted fake model and fake tool executors --
tool selection flow, passage accumulation with program-attached
citations, the one-repair retry, the step cap, and tool-error
feedback. Not covered: the real model, retriever, and PubMed calls
(those run on the developer's Mac / network).
"""
import json

import agent
import tools


# ---------------- parse_tool_call ----------------

def test_parse_tool_call_valid():
    kind, name, args = tools.parse_tool_call(
        '{"tool": "retrieve_local_corpus", '
        '"arguments": {"query": "canagliflozin", "k": 5}}')
    assert kind == "tool"
    assert name == "retrieve_local_corpus"
    assert args == {"query": "canagliflozin", "k": 5}


def test_parse_tool_call_final_answer():
    kind, name, args = tools.parse_tool_call(
        '{"answer": "HR was 0.70.", "evidence": [1], "abstain": false}')
    assert kind == "final"
    assert name is None and args is None


def test_parse_tool_call_unknown_tool_rejected():
    assert tools.parse_tool_call(
        '{"tool": "delete_everything", "arguments": {}}') is None


def test_parse_tool_call_malformed():
    assert tools.parse_tool_call("I will search for that now.") is None
    assert tools.parse_tool_call('{"tool": "search_pubmed", ') is None


def test_parse_tool_call_prose_around_json():
    kind, name, _ = tools.parse_tool_call(
        'Let me check. {"tool": "search_pubmed", '
        '"arguments": {"query": "finerenone"}} Done.')
    assert (kind, name) == ("tool", "search_pubmed")


# ---------------- calculate_statistics ----------------

def test_percent_reduction_from_ratio():
    # The measured residue: renal composite HR 0.66 -> 34% reduction.
    out = tools.calculate_statistics(
        "percent_reduction_from_ratio", ratio=0.66)
    assert out["result"] == 34.0
    assert out["unit"] == "percent"


def test_absolute_risk_reduction_per_1000_patient_years():
    # CREDENCE primary outcome: 43.2 vs 61.2 per 1000 patient-years.
    out = tools.calculate_statistics(
        "absolute_risk_reduction", event_rate_treatment=43.2,
        event_rate_control=61.2, unit="per_1000_patient_years")
    assert out["result"] == 18.0


def test_nnt_refused_from_person_years_rates():
    # NNT only from fixed-time absolute risk difference. Person-years
    # rates never auto-produce an NNT, in any unit.
    out = tools.calculate_statistics(
        "nnt", event_rate_treatment=43.2, event_rate_control=61.2,
        unit="per_1000_patient_years")
    assert "error" in out
    assert "fixed-time" in out["error"]


def test_arr_direction_control_minus_treatment():
    out = tools.calculate_statistics(
        "absolute_risk_reduction", event_rate_treatment=43.2,
        event_rate_control=61.2, unit="per_1000_patient_years")
    assert out["result"] == 18.0
    assert out["formula"].startswith("61.2 - 43.2")


def test_nnt_proportion():
    out = tools.calculate_statistics(
        "nnt", event_rate_treatment=0.10, event_rate_control=0.15,
        unit="proportion")
    assert out["result"] == 20.0
    assert out["unit"] == "patients"


def test_calculate_statistics_invalid_inputs():
    assert "error" in tools.calculate_statistics(
        "percent_reduction_from_ratio", ratio=-1)
    assert "error" in tools.calculate_statistics(
        "nnt", event_rate_treatment=0.20, event_rate_control=0.15,
        unit="proportion")
    assert "error" in tools.calculate_statistics(
        "absolute_risk_reduction", event_rate_treatment=1.5,
        event_rate_control=0.2, unit="proportion")
    assert "error" in tools.calculate_statistics("made_up_operation")


# ---------------- agent loop (scripted fake model) ----------------

PASSAGE = {"pmid": "30990260", "title": "CREDENCE",
           "text": "Primary outcome HR 0.70. Event rates 43.2 vs 61.2 "
                   "per 1000 patient-years."}


def _scripted(replies):
    """generate_fn that replays canned replies in order."""
    queue = list(replies)
    return lambda messages: queue.pop(0)


def _executors(retrieve_result=None):
    return {
        "retrieve_local_corpus": lambda args: (
            [PASSAGE] if retrieve_result is None else retrieve_result),
        "search_pubmed": lambda args: [],
        "calculate_statistics": lambda args: tools.calculate_statistics(
            args.get("operation"), ratio=args.get("ratio"),
            event_rate_treatment=args.get("event_rate_treatment"),
            event_rate_control=args.get("event_rate_control"),
            unit=args.get("unit", "proportion")),
    }


def test_agent_retrieve_then_final_with_citation():
    replies = [
        json.dumps({"tool": "retrieve_local_corpus",
                    "arguments": {"query": "CREDENCE primary outcome"}}),
        json.dumps({"answer": "The primary outcome hazard ratio was 0.70.",
                    "evidence": [1],
                    "statistics": [{"label": "primary HR",
                                    "value": "0.70"}],
                    "abstain": False}),
    ]
    out = agent.run_agent("What did CREDENCE show?",
                          _scripted(replies), _executors())
    assert out["steps"] == 1
    assert not out["abstained"]
    assert "[PMID 30990260]" in out["answer"]
    assert "Key figures" in out["answer"]


def test_agent_statistics_tool_flow():
    replies = [
        json.dumps({"tool": "retrieve_local_corpus",
                    "arguments": {"query": "CREDENCE event rates"}}),
        json.dumps({"tool": "calculate_statistics",
                    "arguments": {
                        "operation": "absolute_risk_reduction",
                        "event_rate_treatment": 43.2,
                        "event_rate_control": 61.2,
                        "unit": "per_1000_patient_years"}}),
        json.dumps({"answer": "The absolute risk reduction was 18.0 "
                              "per 1000 patient-years.",
                    "evidence": [1], "statistics": [], "abstain": False}),
    ]
    out = agent.run_agent("Absolute risk reduction in CREDENCE?",
                          _scripted(replies), _executors())
    assert [c["tool"] for c in out["tool_calls"]] == [
        "retrieve_local_corpus", "calculate_statistics"]
    assert "18.0" in out["answer"]


def test_agent_repair_retry_on_malformed_reply():
    replies = [
        "I think I should search the corpus first.",
        json.dumps({"answer": "The retrieved literature does not "
                              "cover this.",
                    "evidence": [], "statistics": [], "abstain": True}),
    ]
    out = agent.run_agent("Anything?", _scripted(replies), _executors())
    assert out["abstained"]


def test_agent_step_cap_forces_final():
    tool_reply = json.dumps({"tool": "retrieve_local_corpus",
                             "arguments": {"query": "again"}})
    final_reply = json.dumps(
        {"answer": "The primary outcome hazard ratio was 0.70.",
         "evidence": [1], "statistics": [], "abstain": False})
    # Model keeps calling tools past the cap, then answers when forced.
    replies = [tool_reply] * (agent.MAX_STEPS + 1) + [final_reply]
    out = agent.run_agent("Loop?", _scripted(replies), _executors())
    assert out["steps"] == agent.MAX_STEPS
    assert not out["abstained"]


def test_agent_tool_error_fed_back():
    def boom(args):
        raise RuntimeError("network down")

    executors = _executors(retrieve_result=[])
    executors["search_pubmed"] = boom
    replies = [
        json.dumps({"tool": "retrieve_local_corpus",
                    "arguments": {"query": "new drug"}}),
        json.dumps({"tool": "search_pubmed",
                    "arguments": {"query": "new drug"}}),
        json.dumps({"answer": "The retrieved literature does not "
                              "cover this.",
                    "evidence": [], "statistics": [], "abstain": True}),
    ]
    out = agent.run_agent("New drug?", _scripted(replies), executors)
    assert out["abstained"]
    assert out["steps"] == 2


def test_agent_duplicate_call_not_reexecuted():
    # First live run (2026-12-15) repeated an identical search four
    # times after empty results. The loop must not re-execute a repeat.
    executions = []

    def counting_search(args):
        executions.append(args)
        return []

    executors = _executors()
    executors["search_pubmed"] = counting_search
    dup = json.dumps({"tool": "search_pubmed",
                      "arguments": {"query": "CREDENCE"}})
    replies = [
        dup, dup,
        json.dumps({"tool": "retrieve_local_corpus",
                    "arguments": {"query": "CREDENCE primary outcome"}}),
        json.dumps({"answer": "The primary outcome hazard ratio was 0.70.",
                    "evidence": [1], "statistics": [], "abstain": False}),
    ]
    out = agent.run_agent("CREDENCE?", _scripted(replies), executors)
    assert len(executions) == 1
    assert not out["abstained"]
    assert "[PMID 30990260]" in out["answer"]


def test_agent_empty_result_then_recovery():
    replies = [
        json.dumps({"tool": "retrieve_local_corpus",
                    "arguments": {"query": "nonexistent drug xyz"}}),
        json.dumps({"tool": "search_pubmed",
                    "arguments": {"query": "CREDENCE primary outcome"}}),
        json.dumps({"answer": "The primary outcome hazard ratio was 0.70.",
                    "evidence": [1], "statistics": [], "abstain": False}),
    ]
    executors = _executors(retrieve_result=[])
    executors["search_pubmed"] = lambda args: [PASSAGE]
    out = agent.run_agent("CREDENCE?", _scripted(replies), executors)
    assert not out["abstained"]
    assert out["steps"] == 2


def test_agent_retry_allowed_after_tool_error():
    # Dedup blocks repeats of calls that succeeded or returned empty,
    # but a call that raised (transient network failure) may retry.
    attempts = []

    def flaky_search(args):
        attempts.append(args)
        if len(attempts) == 1:
            raise RuntimeError("network down")
        return [PASSAGE]

    executors = _executors(retrieve_result=[])
    executors["search_pubmed"] = flaky_search
    call = json.dumps({"tool": "search_pubmed",
                       "arguments": {"query": "CREDENCE"}})
    replies = [
        json.dumps({"tool": "retrieve_local_corpus",
                    "arguments": {"query": "CREDENCE"}}),
        call, call,
        json.dumps({"answer": "The primary outcome hazard ratio was 0.70.",
                    "evidence": [1], "statistics": [], "abstain": False}),
    ]
    out = agent.run_agent("CREDENCE?", _scripted(replies), executors)
    assert len(attempts) == 2
    assert not out["abstained"]


def test_agent_nnt_without_calculator_rejected_then_repaired():
    # Live run 2026-12-15: model reported NNT=55.55 computed itself
    # from person-years rates, never calling the calculator.
    replies = [
        json.dumps({"tool": "retrieve_local_corpus",
                    "arguments": {"query": "CREDENCE"}}),
        json.dumps({"answer": "Rate difference was 18.0 per 1000 "
                              "patient-years. The NNT is 55.55.",
                    "evidence": [1], "statistics": [], "abstain": False}),
        json.dumps({"answer": "Event rates were 43.2 vs 61.2 per 1000 "
                              "patient-years, a rate difference of 18.0 "
                              "per 1000 patient-years. A conventional "
                              "NNT cannot be calculated directly from "
                              "person-time rates.",
                    "evidence": [1], "statistics": [], "abstain": False}),
    ]
    out = agent.run_agent("ARR and NNT?", _scripted(replies), _executors())
    assert not out["abstained"]
    assert "55.55" not in out["answer"]


def test_agent_first_pubmed_call_redirected_to_local():
    replies = [
        json.dumps({"tool": "search_pubmed",
                    "arguments": {"query": "CREDENCE primary outcome"}}),
        json.dumps({"tool": "retrieve_local_corpus",
                    "arguments": {"query": "CREDENCE primary outcome"}}),
        json.dumps({"answer": "The primary outcome hazard ratio was 0.70.",
                    "evidence": [1], "statistics": [], "abstain": False}),
    ]
    out = agent.run_agent("CREDENCE?", _scripted(replies), _executors())
    assert [c["tool"] for c in out["tool_calls"]] == ["retrieve_local_corpus"]
    assert not out["abstained"]
