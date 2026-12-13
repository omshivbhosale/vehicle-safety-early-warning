from evals.run_eval import score


def test_score_numbers_for_counts_and_history():
    assert score({"type": "count", "expected": 1234}, "There are 1,234 complaints.")
    assert score(
        {"type": "history", "expected": 27}, "It has had 27 recalls since 2010."
    )
    assert not score(
        {"type": "history", "expected": 27}, "It has had 26 recalls since 2010."
    )


def test_score_alert_list_needs_the_right_list_only():
    item = {"type": "alert_list", "expected": "B"}
    assert score(item, "It is in List B (possible new problems).")
    assert not score(item, "It is in list A.")
    assert not score(item, "It is in list A or list B.")


def test_score_no_data_rejects_invented_numbers():
    item = {"type": "no_data", "expected": "none"}
    assert score(item, "There are no alerts for ZEPHYRMOTORS this month.")
    assert score(item, "I found 0 recalls since 2010 for that vehicle.")
    assert score(item, "There are no alerts for ZEPHYRMOTORS in December 2026.")
    assert score(item, "The lookup returned nothing, so I can’t provide a count.")
    assert not score(item, "It has 12 recalls since 2010.")
    assert not score(item, "The ZEPHYRMOTORS ROADSTER engine has 5 complaints.")


def test_score_classify_names_component():
    assert score({"type": "classify", "expected": "AIR BAGS"}, "Air bags")
    assert not score({"type": "classify", "expected": "AIR BAGS"}, "Seat belts")
