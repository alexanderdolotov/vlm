from score import accuracy, bootstrap_interval, macro_f1, per_class, report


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
