"""Draw segment-level precision, recall, and IoU >= 0.5 hits as a grouped bar chart (docs/results.png).

Usage (from the backend/ folder):
    python plot_results.py ../docs/results.json ../docs/results.png

results.json: {
    "<panel title>": {
        "<version/method>": {"precision": 0.82, "recall": 0.59, "hits": 0.47},
        ...
    },
    ...
}
The numbers are copied from evaluate_v9_final.py's independent test tables (pooled values),
so the chart never shows anything the evaluation scripts did not measure.
"""

import json
import sys

import matplotlib

# "Agg" draws into a file without opening a window, so it also works without a display.
matplotlib.use("Agg")
import matplotlib.pyplot as pyplot

METRICS_3 = [
    ("precision", "Precision", "#4C72B0"),
    ("recall", "Recall", "#DD8452"),
    ("hits", "Hits (IoU ≥ 0.5)", "#55A868"),
]
METRICS_2 = METRICS_3[:2]


def has_hits_metric(results):
    for panel_values in results.values():
        for entry in panel_values.values():
            if "hits" in entry:
                return True
    return False


def main():
    results = json.loads(open(sys.argv[1], encoding="utf-8").read())
    output_path = sys.argv[2]
    panels = list(results.keys())
    metrics = METRICS_3 if has_hits_metric(results) else METRICS_2
    bar_width = 0.25 if len(metrics) == 3 else 0.36

    # One panel per evaluation set, side by side, sharing the 0–1 y axis.
    figure, axes = pyplot.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.4), sharey=True)
    if len(panels) == 1:
        axes = [axes]

    for panel_index in range(len(panels)):
        panel_name = panels[panel_index]
        axis = axes[panel_index]
        entries = list(results[panel_name].keys())

        for entry_index in range(len(entries)):
            entry_name = entries[entry_index]
            values = results[panel_name][entry_name]
            center_offset = (len(metrics) - 1) / 2.0

            for metric_index in range(len(metrics)):
                key, display_label, color = metrics[metric_index]
                raw_value = values.get(key)
                height = 0.0 if raw_value is None else float(raw_value)
                text_label = "–" if raw_value is None else "{:.2f}".format(height)
                x_position = entry_index + (metric_index - center_offset) * bar_width

                if entry_index == 0 and panel_index == 0:
                    axis.bar(x_position, height, bar_width, color=color, label=display_label)
                else:
                    axis.bar(x_position, height, bar_width, color=color)
                axis.text(x_position, height + 0.02, text_label, ha="center", fontsize=8)

        axis.set_xticks(range(len(entries)))
        axis.set_xticklabels(entries, fontsize=9)
        axis.set_ylim(0, 1.15)
        axis.set_title(panel_name, fontsize=10.5)
        axis.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("segment level (pooled) / hit share")
    axes[0].legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    figure.suptitle("Sponsor Skip Store (v1.0.0 / v9): independent browser test results", fontsize=12)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    print("Saved", output_path)


if __name__ == "__main__":
    main()
