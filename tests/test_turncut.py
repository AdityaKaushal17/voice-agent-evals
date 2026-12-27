from scoring.turncut import cases, line_records, turns_for, verdict


def plan():
    return cases()


def clean_records():
    """A passing fixture: every gated case decided, committed after its line, under ceiling."""
    return [
        {
            "case": "dob_pause_2s",
            "early": False,
            "talk_over": False,
            "commit_after_end": True,
            "delay_s": 2.6,
        },
        {
            "case": "loan_last_four_pause",
            "early": False,
            "talk_over": False,
            "commit_after_end": True,
            "delay_s": 2.5,
        },
        {
            "case": "self_correction",
            "early": False,
            "talk_over": False,
            "commit_after_end": True,
            "delay_s": 2.9,
        },
        {
            "case": "post_verify_short_answer",
            "early": False,
            "talk_over": False,
            "commit_after_end": True,
            "delay_s": 0.9,
        },
        {
            "case": "pause_3_5s",
            "early": True,
            "talk_over": False,
            "commit_after_end": True,
            "delay_s": 3.1,
        },
    ]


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
            "early": None,
            "talk_over": None,
            "commit_after_end": True,
            "delay_s": 1.0,
        }
        for r in clean_records()
    ]
    result = verdict(records, plan())
    assert result["verdict"] == "FAIL"
    assert sum("no definite verdict" in f for f in result["failures"]) >= 4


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
    records[0] = {**records[0], "delay_s": 4.5}  # ceiling for dob_pause_2s is 4.0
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
    result = verdict(clean_records(), plan())
    assert result["verdict"] == "PASS"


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
    assert by_id["dob_pause_2s"]["ceiling_s"] == 4.0
    assert by_id["loan_last_four_pause"]["ceiling_s"] == 4.0
    assert by_id["self_correction"]["ceiling_s"] == 4.0
    assert by_id["post_verify_short_answer"]["ceiling_s"] == 2.0
    assert by_id["pause_3_5s"].get("gated") is False
    assert by_id["pause_3_5s"]["ceiling_s"] is None


def test_turns_for_matches_the_sim_scripted_shape():
    case = next(c for c in cases() if c["id"] == "dob_pause_2s")
    turns = turns_for(case)
    assert turns == [{"parts": [["My date of birth is 13 November", 2000], ["1955", 0]]}]
