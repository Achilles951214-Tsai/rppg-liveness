from liveness_agent import summarize


def log(name, verdict, seq=("scan|combined",), tools=2, seconds=1.0, steps=()):
    return {"video": name, "verdict": verdict, "tool_sequence": list(seq),
            "n_tool_calls": tools, "seconds": seconds, "steps": list(steps)}


def test_summary_counts():
    logs = [log("a", "live"), log("b", "not_live"), log("c", "inconclusive"),
            log("d", "agent_failed"), log("e", "live")]
    labels = {"a": "live", "b": "live", "c": "not_live", "d": "not_live", "e": "not_live"}
    s = summarize(logs, labels)
    assert (s["correct"], s["false_reject"], s["false_accept"],
            s["inconclusive"], s["failed"], s["n_videos"]) == (1, 1, 1, 1, 1, 5)


def test_distinct_sequences():
    logs = [log("a", "live", seq=["scan|forehead"]), log("b", "live", seq=["scan|forehead"]),
            log("c", "live", seq=["scan|combined"])]
    s = summarize(logs, {"a": "live", "b": "live", "c": "live"})
    assert s["distinct_sequences"] == 2


def test_means_and_rejections():
    rej = {"final_attempt": {}, "violations": [{"code": "value_mismatch", "message": "m"}]}
    logs = [log("a", "live", tools=2, seconds=1.0, steps=[rej]),
            log("b", "live", tools=4, seconds=3.0, steps=[rej, rej])]
    s = summarize(logs, {"a": "live", "b": "live"})
    assert (s["mean_tool_calls"], s["mean_seconds"], s["rejections"]) == (3.0, 2.0, 3)


def test_empty_logs():
    s = summarize([], {})
    assert s["n_videos"] == 0 and s["mean_tool_calls"] == 0
