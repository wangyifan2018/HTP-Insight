from scripts.run_qwen_cp_frame_android import acceptance, read_frames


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


def test_chain_candidate_records_each_stage_and_compares_codes(tmp_path):
    path = tmp_path / "frames.csv"
    path.write_text(
        "cycle,arm,case,wall_us,execute_us,host_us,codes,step_execute_us\n"
        "0,lookup_a,0,100,90,10,1 2,40 50\n"
        "0,candidate_chain,0,80,70,10,1 3,30 40\n"
        "0,lookup_b,0,101,91,10,1 2,41 50\n"
    )
    timings, exact = read_frames(path, 1, 1, [1, 1], "chain")
    assert exact == {"candidate_chain": 0, "lookup_b": 1}
    assert timings["candidate_chain"]["execute_us"]["p50"] == 70
    assert acceptance(timings, exact, 1, "chain")["performance_passed"]
