import pytest

from benchmarks.reviewer_report import summarize


def panel():
    spec = dict(arms=["direct", "carbon"], families=["a", "b"], seeds=[1, 2], replicates=2)
    candidates = []
    trials = []
    for arm in spec["arms"]:
        for rep in range(spec["replicates"]):
            attempts = [{"wall_s": 2 + rep}] if arm == "direct" else [
                {"wall_s": 10, "status": "timeout"}, {"wall_s": 1, "status": "completed"}]
            candidates.append(dict(arm=arm, replicate=rep, attempts=attempts))
            for family in spec["families"]:
                for seed in spec["seeds"]:
                    passed = seed == 1 if arm == "direct" or family == "a" else seed == 2
                    trials.append(dict(arm=arm, replicate=rep, family=family, seed=seed, passed=passed))
    return spec, candidates, trials


def test_pairing_and_attribution_of_attempts():
    spec, candidates, trials = panel()
    report = summarize(spec, candidates[::-1], trials[::-1])
    assert report["case_layouts"] == 4
    assert report["draft_replicates"] == 2
    direct, carbon = (report["systems"][arm] for arm in spec["arms"])
    assert direct["attempted_model_calls"] == 2
    assert carbon["attempted_model_calls"] == 6
    assert [r["model_wall_s"] for r in carbon["replicates"]] == [13, 14]
    assert carbon["total_model_wall_s"] == 27
    assert carbon["median_model_wall_s_per_draft"] == 13.5
    assert carbon["passed"] == direct["passed"] == 4
    assert carbon["assigned"] == 8
    assert carbon["wins_vs_direct"] == carbon["losses_vs_direct"] == 2
    assert carbon["passed_by_family"] == {"a": 2, "b": 2}


def test_one_miss_disqualifies_only_the_affected_draft_and_system():
    spec, candidates, rows = panel()
    for row in rows:
        row["passed"] = True
    rows[0]["passed"] = False
    systems = summarize(spec, candidates, rows)["systems"]
    arm, rep = rows[0]["arm"], rows[0]["replicate"]
    for key, system in systems.items():
        assert system["all_layouts_passed"] == (key != arm)
        for draft in system["replicates"]:
            assert draft["all_layouts_passed"] == ((key, draft["replicate"]) != (arm, rep))


@pytest.mark.parametrize("problem", ["duplicate", "missing", "wrong_seed", "non_boolean",
                                     "missing_draft", "duplicate_draft", "missing_attempts", "bad_time"])
def test_incomplete_or_ambiguous_evidence_rejected(problem):
    spec, candidates, rows = panel()
    if problem == "duplicate":
        rows.append(rows[0])
    elif problem == "missing":
        rows.pop()
    elif problem == "wrong_seed":
        rows[0]["seed"] = True
    elif problem == "non_boolean":
        rows[0]["passed"] = "false"
    elif problem == "missing_draft":
        candidates.pop()
    elif problem == "duplicate_draft":
        candidates.append(candidates[0])
    elif problem == "missing_attempts":
        del candidates[0]["attempts"]
    else:
        candidates[0]["attempts"][0]["wall_s"] = float("nan")
    with pytest.raises(ValueError):
        summarize(spec, candidates, rows)
