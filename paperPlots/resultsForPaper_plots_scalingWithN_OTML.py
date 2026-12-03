#!/usr/bin/env python3
"""
Generate scaling-with-N plots for the OT+ML JSON outputs.

This adapts the logic in paperPlots/resultsForPaper_plots_scalingWithN.ipynb
to the JSON files produced by the OT_ML scripts.

Default behavior:
  - plots relative AUC versus N
  - generates one figure each for:
      * kNN classification
      * anomaly kNN
      * OneClassSVM
  - generates a combined anomaly-kNN/OneClassSVM comparison when both
    families are selected

Example:
  python3 paperPlots/resultsForPaper_plots_scalingWithN_OTML.py

Optional:
  python3 paperPlots/resultsForPaper_plots_scalingWithN_OTML.py --metric max_si
  python3 paperPlots/resultsForPaper_plots_scalingWithN_OTML.py --families knn_classification one_class_svm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "paperPlots" / "Scaling"

N_EVENTS_LIST = [100, 500, 1000, 2000]
SIG_ALIAS_LIST = ["sig_A", "sig_h0", "sig_hch", "sig_LQ"]
SIG_LABELS = {
    "sig_A": r"$A$",
    "sig_h0": r"$h^0$",
    "sig_hch": r"$h^\pm$",
    "sig_LQ": r"$LQ$",
}
GROUND_SPACE_LABELS = {
    "2D": r"$2D$",
    "3D": r"$3D$",
    "2DpTDiff": r"$2D_{\Delta p_T}$",
    "3D_chord": r"$3D_{chord}$",
}
GROUND_SPACE_STYLES = {
    "2D": {"color": "#005F73", "marker": "o"},
    "3D": {"color": "#EE9B00", "marker": "s"},
    "2DpTDiff": {"color": "#9B2226", "marker": "^"},
    "3D_chord": {"color": "#0A9396", "marker": "D"},
}
ANOMALY_METHOD_KEYS = ("anomaly_knn", "one_class_svm")
ANOMALY_METHOD_LABELS = {
    "anomaly_knn": "Anomaly kNN",
    "one_class_svm": "One-class SVM",
}
ANOMALY_METHOD_STYLES = {
    "anomaly_knn": {"color": "#F29F05", "marker": "s"},
    "one_class_svm": {"color": "#0F9D9A", "marker": "o"},
}
REFERENCE_LINE_COLOR = "#D5D5D5"
REFERENCE_LINESTYLE = "--"
REFERENCE_LINEWIDTH = 1.5
REFERENCE_LINE_VALUES = {
    "relative_auc": [0.90, 0.95, 1.0, 1.05, 1.10, 1.20, 1.30],
    "relative_max_si": [0.50, 0.80, 1.0, 1.20],
}

METRIC_INDEX = {
    "auc": 0,
    "fpr": 1,
    "tpr": 2,
    "SI": 3,
    "fprInv": 4,
    "F1": 5,
}
BASE_TPR = np.linspace(0.0, 1.0, 101)

FAMILY_CONFIGS = {
    "knn_classification": {
        "title": "kNN Classification",
        "slug": "knn_classification",
        "patterns": {
            "2D": "results/JSON_Files/kNN_distance_matrix_2D_N{n}.json",
            "3D": "results/JSON_Files/kNN_distance_matrix_3D_N{n}.json",
            "2DpTDiff": "results/JSON_Files/kNN_distance_matrix_2DpTDiff_N{n}.json",
            "3D_chord": "results/JSON_Files/kNN_distance_matrix_3D_chord_N{n}.json",
        },
    },
    "anomaly_knn": {
        "title": "Anomaly kNN",
        "slug": "anomaly_knn",
        "patterns": {
            "2D": "results/JSON_Files/kNN_2D_anomalyaug_N{n}.json",
            "3D": "results/JSON_Files/kNN_3D_anomalyaug_N{n}.json",
            "2DpTDiff": "results/JSON_Files/kNN_2DpTDiff_anomalyaug_N{n}.json",
            "3D_chord": "results/JSON_Files/kNN_3D_chord_anomalyaug_N{n}.json",
        },
    },
    "one_class_svm": {
        "title": "OneClassSVM",
        "slug": "one_class_svm",
        "patterns": {
            "3D": "results/JSON_Files/OneClassSVM_3D_N{n}.json",
            "3D_chord": "results/JSON_Files/OneClassSVM_3D_chord_N{n}.json",
        },
    },
}


def import_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "matplotlib is required to render the plots. "
            "Run this script in the same Python environment you use for notebooks."
        ) from exc

    return plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metric",
        choices=["auc", "relative_auc", "max_si", "relative_max_si"],
        default="relative_auc",
        help="Metric to plot. Default: relative_auc",
    )
    parser.add_argument(
        "--min-tpr",
        type=float,
        default=0.2,
        help="Minimum TPR used when extracting max SI. Default: 0.2",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for output figures. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--families",
        nargs="+",
        choices=list(FAMILY_CONFIGS.keys()),
        default=list(FAMILY_CONFIGS.keys()),
        help="Which method families to plot. Default: all",
    )
    parser.add_argument(
        "--combined-only",
        action="store_true",
        help=(
            "Only render the combined anomaly-kNN/OneClassSVM comparison. "
            "The two required families are selected automatically."
        ),
    )
    return parser.parse_args()


def sort_repeat_keys(keys):
    return sorted(keys, key=lambda key: int(str(key).replace("repeat", "")))


def normalize_repeat_signal_structure(data):
    if not data:
        return data

    top_key = next(iter(data))
    if str(top_key).startswith("repeat"):
        return data

    if str(top_key).startswith("sig_"):
        first_signal = next(iter(data.values()))
        repeat_keys = sort_repeat_keys(first_signal.keys())
        return {
            repeat: {sig_alias: data[sig_alias][repeat] for sig_alias in data}
            for repeat in repeat_keys
        }

    raise ValueError(f"Unrecognized JSON structure with top-level key '{top_key}'.")


def load_json(path: Path):
    with path.open() as handle:
        raw = json.load(handle)
    return normalize_repeat_signal_structure(raw)


def get_signal_entry(repeat_dict, signal_alias):
    if signal_alias in repeat_dict:
        return repeat_dict[signal_alias]

    roc_key = f"ROC_metric_{signal_alias}"
    if roc_key in repeat_dict:
        return repeat_dict[roc_key]

    raise KeyError(f"Could not find signal alias '{signal_alias}' in repeat entry.")


def extract_metric_from_entry(entry, metric_name):
    if isinstance(entry, dict):
        return np.asarray(entry[metric_name], dtype=np.float64)

    return np.asarray(entry[METRIC_INDEX[metric_name]], dtype=np.float64)


def summarize_auc(data, signal_alias):
    repeat_keys = sort_repeat_keys(data.keys())
    auc_values = []
    for repeat in repeat_keys:
        entry = get_signal_entry(data[repeat], signal_alias)
        auc_values.append(float(extract_metric_from_entry(entry, "auc")))

    auc_values = np.asarray(auc_values, dtype=np.float64)
    return float(np.mean(auc_values)), float(np.std(auc_values))


def summarize_max_si(data, signal_alias, min_tpr):
    repeat_keys = sort_repeat_keys(data.keys())
    si_curves = []

    for repeat in repeat_keys:
        entry = get_signal_entry(data[repeat], signal_alias)
        si_curves.append(extract_metric_from_entry(entry, "SI"))

    si_curves = np.asarray(si_curves, dtype=np.float64)
    mean_si = np.mean(si_curves, axis=0)
    std_si = np.std(si_curves, axis=0)

    valid_mask = BASE_TPR >= min_tpr
    trimmed_mean = mean_si[valid_mask]
    trimmed_std = std_si[valid_mask]
    max_index = int(np.argmax(trimmed_mean))

    return float(trimmed_mean[max_index]), float(trimmed_std[max_index])


def summarize_metric(path: Path, signal_alias, metric_mode, min_tpr):
    data = load_json(path)

    if metric_mode in {"auc", "relative_auc"}:
        return summarize_auc(data, signal_alias)
    if metric_mode in {"max_si", "relative_max_si"}:
        return summarize_max_si(data, signal_alias, min_tpr)

    raise ValueError(f"Unsupported metric mode '{metric_mode}'.")


def collect_family_results(family_key, metric_mode, min_tpr):
    family = FAMILY_CONFIGS[family_key]
    family_results = {}
    skipped = {}

    for ground_space, pattern in family["patterns"].items():
        paths = [ROOT / pattern.format(n=n_events) for n_events in N_EVENTS_LIST]
        missing_n = [n for n, path in zip(N_EVENTS_LIST, paths) if not path.exists()]
        if missing_n:
            skipped[ground_space] = missing_n
            continue

        signal_results = {
            signal_alias: {"mean": [], "std": []} for signal_alias in SIG_ALIAS_LIST
        }
        for path in paths:
            for signal_alias in SIG_ALIAS_LIST:
                mean_val, std_val = summarize_metric(
                    path, signal_alias, metric_mode, min_tpr
                )
                signal_results[signal_alias]["mean"].append(mean_val)
                signal_results[signal_alias]["std"].append(std_val)

        if metric_mode.startswith("relative_"):
            for signal_alias in SIG_ALIAS_LIST:
                baseline = signal_results[signal_alias]["mean"][0]
                signal_results[signal_alias]["mean"] = [
                    value / baseline for value in signal_results[signal_alias]["mean"]
                ]
                signal_results[signal_alias]["std"] = [
                    value / baseline for value in signal_results[signal_alias]["std"]
                ]

        family_results[ground_space] = signal_results

    return family_results, skipped


def metric_ylabel(metric_mode):
    labels = {
        "auc": "AUC",
        "relative_auc": "Relative AUC / AUC(N=100)",
        "max_si": "maxSI",
        "relative_max_si": "Relative maxSI / maxSI(N=100)",
    }
    return labels[metric_mode]


def metric_title(metric_mode):
    labels = {
        "auc": "AUC as a function of N",
        "relative_auc": "Relative AUC as a function of N",
        "max_si": "maxSI as a function of N",
        "relative_max_si": "Relative maxSI as a function of N",
    }
    return labels[metric_mode]


def compute_ylim(family_results, metric_mode):
    y_values = []
    for signal_results in family_results.values():
        for signal_alias in SIG_ALIAS_LIST:
            mean_values = np.asarray(signal_results[signal_alias]["mean"], dtype=float)
            std_values = np.asarray(signal_results[signal_alias]["std"], dtype=float)
            y_values.extend((mean_values - std_values).tolist())
            y_values.extend((mean_values + std_values).tolist())

    if not y_values:
        return None

    y_min = min(y_values)
    y_max = max(y_values)

    if metric_mode.startswith("relative_"):
        y_min = min(y_min, 0.95)
        y_max = max(y_max, 1.05)

    pad = 0.05 * (y_max - y_min if y_max > y_min else 1.0)
    return y_min - pad, y_max + pad


def add_reference_lines(ax, metric_mode, x_limits):
    for y_value in REFERENCE_LINE_VALUES.get(metric_mode, []):
        ax.plot(
            x_limits,
            [y_value, y_value],
            color=REFERENCE_LINE_COLOR,
            linestyle=REFERENCE_LINESTYLE,
            linewidth=REFERENCE_LINEWIDTH,
            zorder=0,
        )


def plot_family(family_key, metric_mode, min_tpr, output_dir: Path):
    plt = import_matplotlib()
    family = FAMILY_CONFIGS[family_key]
    family_results, skipped = collect_family_results(family_key, metric_mode, min_tpr)

    if not family_results:
        print(f"[skip] {family['title']}: no complete N-series found.")
        return None

    ordered_ground_spaces = [
        ground_space
        for ground_space in family["patterns"]
        if ground_space in family_results
    ]

    fig, axes = plt.subplots(1, len(SIG_ALIAS_LIST), figsize=(16, 4.5), sharey=True)
    if len(SIG_ALIAS_LIST) == 1:
        axes = [axes]

    y_limits = compute_ylim(family_results, metric_mode)
    x_limits = (min(N_EVENTS_LIST) - 50, max(N_EVENTS_LIST) + 100)

    legend_handles = None
    legend_labels = None
    for axis, signal_alias in zip(axes, SIG_ALIAS_LIST):
        for ground_space in ordered_ground_spaces:
            style = GROUND_SPACE_STYLES.get(ground_space, {})
            label = GROUND_SPACE_LABELS.get(ground_space, ground_space)
            mean_values = family_results[ground_space][signal_alias]["mean"]
            std_values = family_results[ground_space][signal_alias]["std"]

            axis.errorbar(
                N_EVENTS_LIST,
                mean_values,
                yerr=std_values,
                label=label,
                linewidth=2.0,
                markersize=6,
                capsize=3,
                **style,
            )

        axis.set_xlim(*x_limits)
        add_reference_lines(axis, metric_mode, x_limits)
        axis.grid(alpha=0.18, linestyle=":")
        axis.set_title(SIG_LABELS[signal_alias], fontsize=14)
        axis.set_xlabel(r"$N$", fontsize=12)
        axis.set_xticks(N_EVENTS_LIST)
        if y_limits is not None:
            axis.set_ylim(*y_limits)

        if legend_handles is None:
            legend_handles, legend_labels = axis.get_legend_handles_labels()

    axes[0].set_ylabel(metric_ylabel(metric_mode), fontsize=12)
    fig.suptitle(f"{family['title']}: {metric_title(metric_mode)}", fontsize=16)

    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=min(len(legend_labels), 4),
            frameon=False,
            fontsize=11,
        )

    fig.tight_layout(rect=(0, 0.07, 1, 0.92))
    output_dir.mkdir(parents=True, exist_ok=True)

    output_stem = output_dir / f"{family['slug']}_{metric_mode}_scaling_with_N"
    pdf_path = output_stem.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"[saved] {pdf_path}")
    for ground_space, missing_n in skipped.items():
        print(
            f"[skip] {family['title']} | {ground_space}: missing files for N = {missing_n}"
        )

    return pdf_path


def plot_anomaly_method_comparison(metric_mode, min_tpr, output_dir: Path):
    """Compare anomaly-detection methods with one ground space per row."""
    plt = import_matplotlib()
    results_by_method = {}
    skipped_by_method = {}

    for method_key in ANOMALY_METHOD_KEYS:
        method_results, skipped = collect_family_results(
            method_key, metric_mode, min_tpr
        )
        results_by_method[method_key] = method_results
        skipped_by_method[method_key] = skipped

    shared_ground_spaces = [
        ground_space
        for ground_space in FAMILY_CONFIGS[ANOMALY_METHOD_KEYS[0]]["patterns"]
        if all(
            ground_space in results_by_method[method_key]
            for method_key in ANOMALY_METHOD_KEYS
        )
    ]
    if not shared_ground_spaces:
        print("[skip] Combined anomaly-method comparison: no shared N-series found.")
        return None

    comparison_results = {
        f"{method_key}_{ground_space}": results_by_method[method_key][ground_space]
        for method_key in ANOMALY_METHOD_KEYS
        for ground_space in shared_ground_spaces
    }
    y_limits = compute_ylim(comparison_results, metric_mode)
    x_limits = (0, 2200)

    fig, axes = plt.subplots(
        len(shared_ground_spaces),
        len(SIG_ALIAS_LIST),
        figsize=(14, 5.2),
        sharex=False,
        sharey=True,
        squeeze=False,
    )

    legend_handles = None
    legend_labels = None
    for row_index, ground_space in enumerate(shared_ground_spaces):
        for column_index, signal_alias in enumerate(SIG_ALIAS_LIST):
            axis = axes[row_index, column_index]

            for method_key in ANOMALY_METHOD_KEYS:
                signal_results = results_by_method[method_key][ground_space][
                    signal_alias
                ]
                axis.errorbar(
                    N_EVENTS_LIST,
                    signal_results["mean"],
                    yerr=signal_results["std"],
                    label=ANOMALY_METHOD_LABELS[method_key],
                    linewidth=1.5,
                    markersize=4.5,
                    capsize=0,
                    **ANOMALY_METHOD_STYLES[method_key],
                )

            axis.set_xlim(*x_limits)
            if y_limits is not None:
                axis.set_ylim(*y_limits)
            add_reference_lines(axis, metric_mode, x_limits)
            if metric_mode.startswith("relative_"):
                axis.axhline(
                    1.0,
                    color="#888888",
                    linestyle="--",
                    linewidth=1.1,
                    zorder=0.1,
                )
            axis.set_xticks(N_EVENTS_LIST)
            axis.tick_params(
                labelbottom=row_index == len(shared_ground_spaces) - 1,
                labelleft=column_index == 0,
                labelsize=9,
            )
            if row_index == len(shared_ground_spaces) - 1:
                axis.set_xticklabels([str(n_events) for n_events in N_EVENTS_LIST])
                axis.set_xlabel(r"$N$", fontsize=12, labelpad=2)

            for spine in axis.spines.values():
                spine.set_linewidth(0.8)

            if legend_handles is None:
                legend_handles, legend_labels = axis.get_legend_handles_labels()

    if y_limits is not None:
        tick_step = 0.05 if metric_mode.startswith("relative_") else None
        if tick_step is not None:
            first_tick = np.ceil(y_limits[0] / tick_step) * tick_step
            last_tick = np.floor(y_limits[1] / tick_step) * tick_step
            y_ticks = np.arange(first_tick, last_tick + tick_step / 2, tick_step)
            y_ticks = y_ticks[
                (y_ticks - y_limits[0] >= tick_step / 2)
                & (y_limits[1] - y_ticks >= tick_step / 2)
            ]
            axes[0, 0].set_yticks(y_ticks)

    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.005),
            ncol=len(legend_labels),
            frameon=False,
            fontsize=12,
        )

    # Match the paper-grid style: touching panels, row labels, and column headers.
    fig.subplots_adjust(
        left=0.09,
        right=0.995,
        bottom=0.19,
        top=0.93,
        wspace=0.0,
        hspace=0.0,
    )
    for column_index, signal_alias in enumerate(SIG_ALIAS_LIST):
        axes[0, column_index].set_title(
            SIG_LABELS[signal_alias],
            fontsize=14,
            pad=4,
        )
    for row_index, ground_space in enumerate(shared_ground_spaces):
        axis_position = axes[row_index, 0].get_position()
        fig.text(
            0.047,
            (axis_position.y0 + axis_position.y1) / 2,
            GROUND_SPACE_LABELS.get(ground_space, ground_space),
            ha="center",
            va="center",
            rotation=90,
            fontsize=13,
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_stem = (
        output_dir / f"anomaly_detection_methods_{metric_mode}_scaling_with_N"
    )
    pdf_path = output_stem.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    print(f"[saved] {pdf_path}")
    for method_key, skipped in skipped_by_method.items():
        for ground_space, missing_n in skipped.items():
            print(
                f"[skip] {ANOMALY_METHOD_LABELS[method_key]} | {ground_space}: "
                f"missing files for N = {missing_n}"
            )

    return pdf_path


def main():
    args = parse_args()
    if not args.combined_only:
        for family_key in args.families:
            plot_family(
                family_key=family_key,
                metric_mode=args.metric,
                min_tpr=args.min_tpr,
                output_dir=args.output_dir,
            )

    selected_families = (
        set(ANOMALY_METHOD_KEYS) if args.combined_only else set(args.families)
    )
    if set(ANOMALY_METHOD_KEYS).issubset(selected_families):
        plot_anomaly_method_comparison(
            metric_mode=args.metric,
            min_tpr=args.min_tpr,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
