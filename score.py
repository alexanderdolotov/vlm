"""Score prediction files: per-class precision/recall/F1, macro F1, confusion matrix.

Intervals are 95% bootstrap intervals that resample whole photos, because crops cut from
the same photo are not independent.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import tracking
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


def metrics(records):
    """The scores as {name: number}, for experiment tracking."""
    values = {"scored": len(records), "accuracy": accuracy(records), "macro_f1": macro_f1(records),
              "unreadable": sum(r["pred"] == "invalid" for r in records)}
    for label, (precision, recall, f1, support) in per_class(records).items():
        if support:
            values.update({f"precision/{label}": precision, f"recall/{label}": recall, f"f1/{label}": f1})
    return values


def log_scores(path, records):
    """One MLflow run for a prediction file, with intervals; does nothing unless tracking is on."""
    with tracking.run(Path(path).stem, {"file": Path(path).name}, tags={"kind": "score"}) as run_id:
        if not run_id:
            return
        values = metrics(records)
        for name, metric in (("accuracy", accuracy), ("macro_f1", macro_f1)):
            values[f"{name}_low"], values[f"{name}_high"] = bootstrap_interval(records, metric)
        tracking.log_metrics(values)
        tracking.log_artifact(path)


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


def same_crops(results):
    return len({frozenset(r.get("file") for r in records) for records in results.values()}) == 1


def median_seconds(records):
    """The median time per crop, or "-" where it was not measured (predictions made in one batch)."""
    seconds = sorted(r.get("seconds", 0) for r in records)
    median = seconds[len(seconds) // 2]
    return f"{median:.2f}" if median else "-"


def comparison(results):
    """One line per prediction file; results is {name: records}."""
    width = max(len(name) for name in results)
    lines = [f"{'file':{width}s} {'crops':>5s} {'accuracy':>8s} {'macro F1':>8s} {'unreadable':>10s} {'median s':>8s}"]
    for name, records in sorted(results.items(), key=lambda item: -macro_f1(item[1])):
        lines.append(f"{name:{width}s} {len(records):5d} {accuracy(records):8.3f} {macro_f1(records):8.3f} "
                     f"{sum(r['pred'] == 'invalid' for r in records):10d} {median_seconds(records):>8s}")
    if not same_crops(results):
        lines.append("WARNING: these files do not cover the same crops, so the rows are not comparable.")
    return "\n".join(lines)


def markdown(results):
    """Scores only, no per-crop data, so the file can be kept in the repository."""
    def table(header, rows):
        return ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"] + [
            "| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]

    def with_interval(records, metric):
        low, high = bootstrap_interval(records, metric)
        return f"{metric(records):.3f} ({low:.3f} to {high:.3f})"

    ranked = sorted(results.items(), key=lambda item: -macro_f1(item[1]))
    lines = ["# Model comparison", "", "Written by `score.py --save`, best macro F1 first, with 95% intervals.", ""]
    if not same_crops(results):
        lines += ["**Warning: these runs do not cover the same crops, so the rows are not comparable.**", ""]
    rows = []
    for name, records in ranked:
        rows.append([f"`{name}`", len(records), with_interval(records, accuracy), with_interval(records, macro_f1),
                     sum(r["pred"] == "invalid" for r in records), median_seconds(records)])
    lines += table(["Run", "Crops", "Accuracy", "Macro F1", "Unreadable", "Median s"], rows)
    lines += ["", "## F1 by type", ""]
    lines += table(["Run", *LABELS], [
        [f"`{name}`", *(f"{f1:.3f}" for _, _, f1, _ in per_class(records).values())] for name, records in ranked])
    lines += ["", "## Confusion matrices", "", "Rows are the true type, columns the prediction."]
    columns = LABELS + ["invalid"]
    for name, records in ranked:
        counts = Counter((r["label"], r["pred"]) for r in records)
        lines += ["", f"### `{name}`", ""]
        lines += table(["", *columns], [[label, *(counts[label, c] for c in columns)] for label in LABELS])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="prediction files written by classify.py")
    parser.add_argument("--save", metavar="FILE", help="also write the scores to a markdown file")
    args = parser.parse_args()
    results = {}
    for path in args.files:
        records = [json.loads(line) for line in Path(path).read_text().splitlines()]
        print(f"\n=== {path}\n{report(records) if records else 'no predictions'}")
        if records:
            results[Path(path).stem] = records
            log_scores(path, records)
    if len(results) > 1:
        print(f"\n=== side by side\n{comparison(results)}")
    if args.save and results:
        Path(args.save).write_text(markdown(results))
        print(f"\nsaved to {args.save}")


if __name__ == "__main__":
    main()
