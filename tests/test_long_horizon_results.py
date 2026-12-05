from benchmarks.long_horizon_results import summarize


def test_native_terminal_success_overrides_policy_stop_without_losing_early_returns():
    rows = [
        {
            "evidence_source": "simulator",
            "result": {"status": "stopped"},
            "outcome": {
                "native_control_steps": 128,
                "native_score": 1,
                "valid_for_score": True,
                "valid_for_success_rate": True,
                "native_success": True,
            },
        },
        {
            "evidence_source": "simulator",
            "result": {"status": "completed"},
            "outcome": {
                "native_control_steps": 2,
                "native_score": 0,
                "valid_for_score": True,
                "valid_for_success_rate": False,
                "native_success": None,
            },
        },
        {"evidence_source": "simulator", "infrastructure_error": "reset failed"},
        {"evidence_source": "recorded_data"},
    ]
    result = summarize(rows)
    assert result["native_successes"] == 1
    assert result["initialized"] == 2
    assert result["eligible_native_sr"] == 1
    assert result["ineligible_native_sr"] == 1
    assert result["infrastructure_failures"] == 1
    assert result["mean_native_score"] == 0.5
