from score import accuracy, bootstrap_interval, comparison, macro_f1, markdown, median_seconds, per_class, report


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


def test_markdown_has_scores_but_no_per_crop_data():
    run = [{"image_id": 1, "file": "val/123.jpg", "label": "dent", "pred": "dent"}]
    text = markdown({"a": run, "b": run})
    assert "| `a` | 1 | 1.000" in text and "Warning" not in text
    assert "val/123.jpg" not in text
    assert "Warning" in markdown({"a": run, "b": [{**run[0], "file": "val/4.jpg"}]})


def test_a_time_of_zero_is_shown_as_not_measured():
    assert median_seconds([{"seconds": 0.0}] * 3) == "-"
    assert median_seconds([{"seconds": 0.5}] * 3) == "0.50"
