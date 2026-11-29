from scripts.run_qwen_cp_frame_android import acceptance


def timing(candidate, candidate_tail):
    return {arm: {"wall_us": {"p50": p50, "p95": p95}}
            for arm, p50, p95 in (("lookup_a", 195, 202), ("lookup_b", 194, 201),
                                  ("fused", candidate, candidate_tail))}


def test_frame_receipt_keeps_performance_and_precision_separate():
    receipt = acceptance(timing(182, 185), {"fused": 69, "lookup_b": 96}, 96, "fused")
    assert receipt["performance_passed"]
    assert receipt["baseline_exact"]
    assert not receipt["precision_passed"]
    assert not receipt["passed"]


def test_frame_receipt_requires_both_checks_and_a_stable_baseline():
    exact = {"fused": 96, "lookup_b": 96}
    assert acceptance(timing(182, 185), exact, 96, "fused")["passed"]
    assert not acceptance(timing(182, 202), exact, 96, "fused")["passed"]
    assert not acceptance(timing(182, 185), {"fused": 96, "lookup_b": 95}, 96, "fused")["passed"]
