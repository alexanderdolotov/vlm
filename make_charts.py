"""Draw the two README charts: accuracy and macro F1 of every model on the same 120 validation crops.

  python make_charts.py        # reads outputs/, writes charts/*.svg

Each chart comes in a light and a dark version, so GitHub can show the one that suits the reader's
theme. Scores and 95% intervals are computed as score.py computes them. The SVG files hold scores
only, so they can be committed.
"""
from pathlib import Path
from xml.sax.saxutils import escape

from classify import read_records
from score import accuracy, bootstrap_interval, macro_f1, per_class, same_crops

# prediction file in outputs/: (name on the chart, where it runs, trained on CarDD)
RUNS = {
    "hf__gemma4-e2b-mlx-lora__val": ("Gemma 4 E2B, fine-tuned", "local", True),
    "hf__clip-linear-probe-500__val": ("CLIP + classifier, 2,694 crops", "local", True),
    "hf__clip-linear-probe-all__val": ("CLIP + classifier, 6,211 crops", "local", True),
    "openrouter__google-gemini-3.8-flash__val__plain__up896": ("Gemini 3.8 Flash", "cloud", False),
    "openrouter__openai-gpt-4o__val__plain__up896": ("GPT-4o", "cloud", False),
    "hf__Salesforce-blip-itm-large-coco__val": ("BLIP", "local", False),
    "hf__openai-clip-vit-large-patch14__val": ("CLIP, zero-shot", "local", False),
    "ollama__gemma4-e2b-it-qat__val__plain__up896": ("Gemma 4 E2B, untrained (server)", "local", False),
    "hf__gemma4-e2b-mlx-base__val": ("Gemma 4 E2B, untrained (Mac)", "local", False),
    "ollama__llava-7b__val__plain__up896": ("LLaVA 7B", "local", False),
    "hf__florence-community-Florence-2-large__val": ("Florence-2", "local", False),
}
FULL_SPLIT = "full-val__gemma4-e2b-mlx-lora"  # the fine-tuned model on all of val, for the footnote
THEMES = {
    "light": {"surface": "#ffffff", "border": "#e3e3e3", "ink": "#191919", "muted": "#666666",
              "grid": "#e7e7e7", "axis": "#c2c2c2", "trained": "#257de0", "other": "#8f8f8f"},
    "dark": {"surface": "#191919", "border": "#333333", "ink": "#efefef", "muted": "#9c9c9c",
             "grid": "#303030", "axis": "#474747", "trained": "#338ced", "other": "#6e6e6e"},
}


def mean_recall(records):
    """What accuracy on a sample with equal numbers of each type estimates, from a split that is not equal."""
    recalls = [recall for _, recall, _, support in per_class(records).values() if support]
    return sum(recalls) / len(recalls)


# name: (chart label, score on the 120, score of always guessing, like-for-like score on all of val, its wording)
METRICS = {
    "accuracy": ("Accuracy", accuracy, "0.167", mean_recall, ", with each type counted equally,"),
    "f1": ("Macro F1", macro_f1, "0.048", macro_f1, ""),
}
WIDTH, LEFT, RIGHT, TOP, ROW, BAR = 880, 292, 66, 96, 31, 18
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"


def bar_chart(title, rows, notes, theme):
    """An SVG of horizontal bars; rows are (name, where, trained, value, low, high), drawn in order."""
    color = THEMES[theme]
    plot = WIDTH - LEFT - RIGHT
    bottom = TOP + ROW * len(rows)
    height = bottom + 36 + 19 * len(notes)

    def x(value):
        return round(LEFT + value * plot, 1)

    def text(at_x, at_y, words, size=13, fill="ink", extra=""):
        return f'<text x="{at_x}" y="{at_y}" font-size="{size}" fill="{color[fill]}"{extra}>{words}</text>'

    def line(x1, y1, x2, y2, stroke, extra=""):
        return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}"{extra}/>'

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" '
        f'font-family="{FONT}" role="img" aria-label="{escape(title)}">',
        f'<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{height - 1}" rx="8" fill="{color["surface"]}" '
        f'stroke="{color["border"]}"/>',
        text(24, 34, escape(title), size=18, extra=' font-weight="600"'),
        text(24, 56, "Same crops for every model, best first. Thin lines are 95% intervals.", fill="muted"),
    ]
    for at, key, label in ((24, "trained", "Trained on CarDD"), (172, "other", "No CarDD training")):
        out.append(f'<rect x="{at}" y="70" width="11" height="11" rx="2" fill="{color[key]}"/>')
        out.append(text(at + 17, 80, label, fill="muted"))
    for tick in (0, 0.25, 0.5, 0.75, 1):
        out.append(line(x(tick), TOP, x(tick), bottom, color["axis" if tick == 0 else "grid"]))
        out.append(text(x(tick), bottom + 17, f"{tick:g}", size=12, fill="muted", extra=' text-anchor="middle"'))

    for number, (name, where, trained, value, low, high) in enumerate(rows):
        top = TOP + ROW * number + (ROW - BAR) / 2
        middle, end, round_ = top + BAR / 2, x(value), 4
        out.append(text(LEFT - 12, middle + 4.5,
                        f'{escape(name)}<tspan fill="{color["muted"]}"> · {escape(where)}</tspan>',
                        extra=' text-anchor="end"'))
        # square at the baseline, rounded at the data end
        out.append(f'<path class="bar" fill="{color["trained" if trained else "other"]}" d="M{LEFT},{top} H{end - round_} '
                   f'Q{end},{top} {end},{top + round_} V{top + BAR - round_} Q{end},{top + BAR} {end - round_},{top + BAR} '
                   f'H{LEFT} Z"/>')
        whisker = ' stroke-width="1.25" stroke-opacity="0.75"'
        out.append(line(x(low), middle, x(high), middle, color["ink"], whisker))
        for bound in (low, high):
            out.append(line(x(bound), middle - 4, x(bound), middle + 4, color["ink"], whisker))
        out.append(text(x(high) + 8, middle + 4.5, f"{value:.3f}", extra=' style="font-variant-numeric: tabular-nums"'))

    for number, note in enumerate(notes):
        out.append(text(24, bottom + 42 + 19 * number, escape(note), size=12, fill="muted"))
    return "\n".join([*out, "</svg>"]) + "\n"


def main():
    results = {name: read_records(f"outputs/{name}.jsonl") for name in RUNS}
    if not same_crops(results):
        raise SystemExit("the prediction files do not cover the same crops, so they cannot share a chart")
    crops = len(next(iter(results.values())))
    full = read_records(f"outputs/{FULL_SPLIT}.jsonl")
    Path("charts").mkdir(exist_ok=True)
    for slug, (label, metric, guessing, on_all, how) in METRICS.items():
        rows = [(*RUNS[name], metric(records), *bootstrap_interval(records, metric))
                for name, records in results.items()]
        rows.sort(key=lambda row: -row[3])
        notes = [f"{crops} validation crops, 20 of each damage type. Always guessing one type would score {guessing}.",
                 f"This small sample flatters the fine-tuned Gemma: on all {len(full):,} validation crops{how} "
                 f"it scores {on_all(full):.3f}."]
        for theme in THEMES:
            path = Path("charts", f"{slug}-120-{theme}.svg")
            path.write_text(bar_chart(f"{label} by model", rows, notes, theme))
            print(f"wrote {path}")
        print("  " + " | ".join(f"{row[0]} {row[3]:.3f}" for row in rows))


if __name__ == "__main__":
    main()
