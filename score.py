"""Score prediction files: per-class precision/recall/F1, macro F1, confusion matrix.

Intervals are 95% bootstrap intervals that resample whole photos, because crops cut from
the same photo are not independent.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from prepare_crops import LABELS


def per_class(records):
    """{label: (precision, recall, f1, support)}"""
    truth = Counter(r["label"] for r in records)
    predicted = Counter(r["pred"] for r in records)
    hits = Counter(r["label"] for r in records if r["label"] == r["pred"])
    table = {}
    for label in LABELS:
        precision = hits[label] / predicted[label] if predicted[label] else 0.0
        recall = hits[label] / truth[label] if truth[label] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        table[label] = (precision, recall, f1, truth[label])
    return table


def accuracy(records):
    return sum(r["label"] == r["pred"] for r in records) / len(records)


def macro_f1(records):
    """Mean F1 over the classes that occur in the true labels."""
    scores = [f1 for _, _, f1, support in per_class(records).values() if support]
    return sum(scores) / len(scores)


def bootstrap_interval(records, metric, resamples=1000, seed=0):
    photos = {}
    for record in records:
        photos.setdefault(record["image_id"], []).append(record)
    groups = list(photos.values())
    rng = random.Random(seed)
    values = sorted(
        metric([r for group in rng.choices(groups, k=len(groups)) for r in group])
        for _ in range(resamples))
    return values[int(0.025 * (resamples - 1))], values[int(0.975 * (resamples - 1))]


def report(records):
    lines = [f"{len(records)} crops from {len({r['image_id'] for r in records})} photos"]
    for name, metric in (("accuracy", accuracy), ("macro F1", macro_f1)):
        low, high = bootstrap_interval(records, metric)
        lines.append(f"{name:9s} {metric(records):.3f}  [{low:.3f}, {high:.3f}]")
    majority = Counter(r["label"] for r in records).most_common(1)[0][0]
    baseline = [{**r, "pred": majority} for r in records]
    lines.append(f"always answering '{majority}': accuracy {accuracy(baseline):.3f}, macro F1 {macro_f1(baseline):.3f}")
    lines.append(f"\n{'class':14s} {'precision':>9s} {'recall':>7s} {'F1':>6s} {'n':>5s}")
    for label, (precision, recall, f1, support) in per_class(records).items():
        lines.append(f"{label:14s} {precision:9.3f} {recall:7.3f} {f1:6.3f} {support:5d}")
    columns = LABELS + ["invalid"]
    counts = Counter((r["label"], r["pred"]) for r in records)
    lines.append("\nrows: true type, columns: predicted")
    lines.append(" " * 14 + "".join(f"{c.split()[0]:>9s}" for c in columns))
    for label in LABELS:
        lines.append(f"{label:14s}" + "".join(f"{counts[label, c]:9d}" for c in columns))
    seconds = [r["seconds"] for r in records if "seconds" in r]
    if seconds:
        lines.append(f"\nmedian seconds per crop: {sorted(seconds)[len(seconds) // 2]:.2f}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="prediction files written by classify.py")
    args = parser.parse_args()
    for path in args.files:
        records = [json.loads(line) for line in Path(path).read_text().splitlines()]
        print(f"\n=== {path}\n{report(records) if records else 'no predictions'}")


if __name__ == "__main__":
    main()
