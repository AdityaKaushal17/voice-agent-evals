from scoring.turncut import cases, line_records, turns_for, verdict
from sim.turncut import worker_log_path


def plan():
    return cases()


def clean_records():
    """A passing fixture: every gated line decided, committed after its line, under ceiling."""
    return [
        {
            "case": "dob_pause_2s",
            "line": 0,
            "early": False,
            "talk_over": False,
            "commit_after_end": True,
            "delay_s": 2.6,
        },
        {
            "case": "loan_last_four_pause",
            "line": 0,
            "early": False,
            "talk_over": False,
            "commit_after_end": True,
            "delay_s": 2.5,
        },
        {
            "case": "self_correction",
            "line": 0,
            "early": False,
            "talk_over": False,
            "commit_after_end": True,
            "delay_s": 2.9,
        },
        {
            "case": "post_verify_short_answer",
            "line": 0,
            "early": False,
            "talk_over": False,
            "commit_after_end": True,
            "delay_s": 3.0,
        },
        {
            "case": "post_verify_short_answer",
            "line": 1,
            "early": False,
            "talk_over": False,
            "commit_after_end": True,
            "delay_s": 0.9,
        },
        {
            "case": "pause_3_5s",
            "line": 0,
            "early": True,
            "talk_over": False,
            "commit_after_end": True,
            "delay_s": 3.1,
        },
    ]


def test_healthy_two_line_run_passes():
    """post_verify_short_answer has two lines with different ceilings: 4.0 s then 2.0 s.

    A healthy run (line 1 before verification at 3.0 s, line 2 after the restore at 0.9 s) passes,
    because each line is judged against its own ceiling.
    """
    result = verdict(clean_records(), plan())
    assert result["verdict"] == "PASS", result["failures"]


def test_second_line_over_its_own_ceiling_fails():
    """The short answer's 2.0 s ceiling is tighter than the first line's 4.0 s."""
    records = clean_records()
    records[4] = {**records[4], "delay_s": 2.5}
    result = verdict(records, plan())
    assert result["verdict"] == "FAIL"
    assert any("above ceiling 2.0" in f for f in result["failures"])


def test_first_line_may_use_the_wider_ceiling():
    """3.5 s is under line 1's 4.0 s ceiling, so it is not a failure on its own."""
    records = [r for r in clean_records() if r["case"] != "post_verify_short_answer"]
    records += [
        {**clean_records()[3], "delay_s": 3.5},
        clean_records()[4],
    ]
    assert verdict(records, plan())["verdict"] == "PASS"


def test_gated_case_without_evidence_fails():
    """A missing commit or delay is a FAIL, not a pass."""
    records = clean_records()
    records[0] = {**records[0], "commit_after_end": False, "delay_s": None}
    result = verdict(records, plan())
    assert result["verdict"] == "FAIL"
    assert any("no commit seen after the line end" in f for f in result["failures"])


def test_all_inconclusive_fails():
    """Every line without a definite verdict fails the gate."""
    records = [
        {
            "case": r["case"],
            "line": r["line"],
            "early": None,
            "talk_over": None,
            "commit_after_end": True,
            "delay_s": 1.0,
        }
        for r in clean_records()
    ]
    result = verdict(records, plan())
    assert result["verdict"] == "FAIL"
    assert sum("no definite verdict" in f for f in result["failures"]) >= 5


def test_early_cut_fails_even_under_ceiling():
    records = clean_records()
    records[1] = {**records[1], "early": True, "delay_s": 0.1}
    result = verdict(records, plan())
    assert result["verdict"] == "FAIL"
    assert any("early cut" in f for f in result["failures"])


def test_talk_over_fails():
    records = clean_records()
    records[2] = {**records[2], "talk_over": True}
    assert verdict(records, plan())["verdict"] == "FAIL"


def test_delay_above_ceiling_fails():
    records = clean_records()
    records[0] = {**records[0], "delay_s": 4.5}  # ceiling for dob_pause_2s line 0 is 4.0
    result = verdict(records, plan())
    assert result["verdict"] == "FAIL"
    assert any("above ceiling" in f for f in result["failures"])


def test_missing_planned_case_fails():
    records = [r for r in clean_records() if r["case"] != "self_correction"]
    result = verdict(records, plan())
    assert result["verdict"] == "FAIL"
    assert any("planned call missing" in f for f in result["failures"])


def test_ungated_known_limit_does_not_fail():
    """pause_3_5s is reported, not gated: an early cut there is the documented limit."""
    assert verdict(clean_records(), plan())["verdict"] == "PASS"


def test_each_line_is_measured_from_its_own_end():
    """The delay is the first commit at or after that line's end, not a neighbour's commit."""
    call = {
        "timing": [
            {"line_start": 100.0, "line_end": 102.0, "premature_commit": False, "talk_over": False},
            {"line_start": 110.0, "line_end": 112.0, "premature_commit": False, "talk_over": False},
        ],
        "events": [
            {"type": "caller_turn_committed", "received_at": 104.5},
            {"type": "caller_turn_committed", "received_at": 112.75},
        ],
    }
    records = line_records(call)
    assert records[0]["delay_s"] == 2.5  # 104.5 - 102.0, its own end
    assert records[1]["delay_s"] == 0.75  # 112.75 - 112.0


def test_line_without_a_commit_has_no_delay():
    call = {
        "timing": [
            {"line_start": 100.0, "line_end": 102.0, "premature_commit": None, "talk_over": None},
        ],
        "events": [],
    }
    records = line_records(call)
    assert records[0]["commit_after_end"] is False
    assert records[0]["delay_s"] is None


def test_cases_file_holds_the_approved_ceilings():
    by_id = {c["id"]: c for c in cases()}
    assert by_id["dob_pause_2s"]["turns"][0]["ceiling_s"] == 4.0
    assert by_id["loan_last_four_pause"]["turns"][0]["ceiling_s"] == 4.0
    assert by_id["self_correction"]["turns"][0]["ceiling_s"] == 4.0
    post = by_id["post_verify_short_answer"]["turns"]
    assert post[0]["ceiling_s"] == 4.0  # before verification, identity window on
    assert post[1]["ceiling_s"] == 2.0  # after the restore
    assert by_id["pause_3_5s"].get("gated") is False
    assert by_id["pause_3_5s"]["turns"][0]["ceiling_s"] is None


def test_worker_log_does_not_precreate_the_run_directory(tmp_path):
    """sim.run creates runs/<run-id>/ with exist_ok=False, so the worker log must not do it."""
    run_id = "turncut-1-dob_pause_2s"
    path = worker_log_path(run_id, tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("worker log")
    # The call must still be able to create its own run directory after the log exists.
    (tmp_path / run_id).mkdir(exist_ok=False)
    assert path.exists()
    assert path.parent == tmp_path
    assert not path.is_relative_to(tmp_path / run_id)


def test_turns_for_matches_the_sim_scripted_shape():
    case = next(c for c in cases() if c["id"] == "dob_pause_2s")
    turns = turns_for(case)
    assert turns == [{"parts": [["My date of birth is 13 November", 2000], ["1955", 0]]}]
