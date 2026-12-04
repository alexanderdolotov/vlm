from score import accuracy, bootstrap_interval, comparison, macro_f1, per_class, report


def records(pairs):
    return [{"image_id": i // 2, "label": label, "pred": pred} for i, (label, pred) in enumerate(pairs)]


MIXED = records([("dent", "dent"), ("dent", "scratch"), ("scratch", "scratch"), ("crack", "invalid")])


def test_per_class_counts():
    table = per_class(MIXED)
    assert table["dent"] == (1.0, 0.5, 2 / 3, 2)
    assert table["scratch"][:2] == (0.5, 1.0)
    assert table["crack"] == (0.0, 0.0, 0.0, 1)


def test_macro_f1_ignores_classes_with_no_examples():
    assert macro_f1(records([("dent", "dent"), ("scratch", "scratch")])) == 1.0


def test_interval_contains_a_perfect_score():
    perfect = records([("dent", "dent")] * 10)
    assert bootstrap_interval(perfect, accuracy, resamples=50) == (1.0, 1.0)


def test_report_mentions_the_baseline():
    assert "always answering 'dent'" in report(MIXED)


def test_comparison_ranks_files_and_flags_different_crops():
    good = [{"image_id": 1, "file": "a", "label": "dent", "pred": "dent"}]
    bad = [{"image_id": 1, "file": "a", "label": "dent", "pred": "invalid"}]
    table = comparison({"bad": bad, "good": good}).splitlines()
    assert table[1].startswith("good") and table[2].startswith("bad") and len(table) == 3
    assert "WARNING" in comparison({"good": good, "other": [{**good[0], "file": "b"}]})
