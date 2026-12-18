"""Draw precision and recall per method and language as a grouped bar chart (docs/results.png).

Usage (from the backend/ folder):
    python plot_results.py results.json ../docs/results.png

results.json: {"en (test split, 16 videos)": {"keyword": {"precision": 0.5, "recall": 0.3}, ...}, "de (4 videos)": {...}}
The numbers are copied from evaluate.py's table (pooled values), so the chart never shows anything evaluate.py did not measure.
"""

import json
import sys

import matplotlib

# "Agg" draws into a file without opening a window, so it also works without a display.
matplotlib.use("Agg")
import matplotlib.pyplot as pyplot

METHODS = ["keyword", "ml", "embed"]
BAR_WIDTH = 0.38


def main():
    results = json.loads(open(sys.argv[1]).read())
    output_path = sys.argv[2]
    languages = list(results.keys())

    # One panel per language, side by side, sharing the 0–1 y axis.
    figure, axes = pyplot.subplots(1, len(languages), figsize=(5 * len(languages), 4), sharey=True)
    if len(languages) == 1:
        axes = [axes]

    for panel_index in range(len(languages)):
        language = languages[panel_index]
        axis = axes[panel_index]
        for method_index in range(len(METHODS)):
            method = METHODS[method_index]
            values = results[language].get(method, {})
            precision = values.get("precision")
            recall = values.get("recall")
            # None (undefined, e.g. no detection at all) is drawn as 0 and labelled "–".
            if precision is None:
                precision_height = 0
            else:
                precision_height = precision
            if recall is None:
                recall_height = 0
            else:
                recall_height = recall
            # "a if condition else b" is a one-line if/else that returns a value.
            precision_label = "–" if precision is None else "{:.2f}".format(precision)
            recall_label = "–" if recall is None else "{:.2f}".format(recall)

            left = method_index - BAR_WIDTH / 2
            right = method_index + BAR_WIDTH / 2
            if method_index == 0:
                axis.bar(left, precision_height, BAR_WIDTH, color="#4C72B0", label="Precision")
                axis.bar(right, recall_height, BAR_WIDTH, color="#DD8452", label="Recall")
            else:
                axis.bar(left, precision_height, BAR_WIDTH, color="#4C72B0")
                axis.bar(right, recall_height, BAR_WIDTH, color="#DD8452")
            axis.text(left, precision_height + 0.02, precision_label, ha="center", fontsize=8)
            axis.text(right, recall_height + 0.02, recall_label, ha="center", fontsize=8)

        axis.set_xticks(range(len(METHODS)))
        axis.set_xticklabels(METHODS)
        axis.set_ylim(0, 1.12)
        axis.set_title(language)
        axis.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("segment level, pooled")
    axes[0].legend(loc="upper right")
    figure.suptitle("Sponsor detection: precision and recall (preliminary)")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    print("Saved", output_path)


if __name__ == "__main__":
    main()
