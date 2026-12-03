#!/usr/bin/env python3
"""
Generate the ground-space comparison figures for the paper plots.

This script creates three figures in ``paperPlots/GroundSpace``:

1. OT-only AUC comparison across ground spaces using the 2000-event results in
   ``results/OTresults``.
2. Background-rejection ROC comparison for the 3D OT methods together with
   the 3D OT+ML methods using the 2000-event JSON outputs in
   ``results/JSON_Files``.
3. SIC comparison for the same 3D OT and OT+ML methods.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import tempfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "paperPlots" / "GroundSpace"
N_REPEAT = 5
BACKGROUND_REJECTION_FPR_FLOOR = 1e-4
DEFAULT_ROC_MIN_SIGNAL_EFFICIENCY = 0.1
ROC_CENTER_LINEWIDTH = 0.9
ROC_CUTOFF_LINEWIDTH = 0.8
PANEL_GRID_SHAPE = (2, 2)
PANEL_SIDE_INCHES = 2.7
PANEL_MARGIN_INCHES = {"left": 0.80, "right": 0.10, "bottom": 0.66, "top": 0.10}
PANEL_TITLE_FONTSIZE = 15
PANEL_AXIS_LABEL_FONTSIZE = 12
PANEL_TICK_FONTSIZE = 8
PANEL_X_MAX = 1.05
PANEL_TEXT_FONTSIZE = 6.0
PANEL_TEXT_X = 0.05
PANEL_TEXT_CUTOFF_PAD = 0.03
PANEL_TEXT_Y = 0.865
PANEL_TEXT_LINE_STEP = 0.052
PANEL_LABEL_X = 0.96
PANEL_LABEL_Y = 0.98

SIG_ALIAS_LIST = ["sig_A", "sig_h0", "sig_hch", "sig_LQ"]
SIG_LABELS = {
    "sig_A": r"$A$",
    "sig_h0": r"$h^0$",
    "sig_hch": r"$h^\pm$",
    "sig_LQ": r"$LQ$",
}

GROUND_SPACE_ORDER = ["2D", "2DpTDiff", "3D", "3D_chord"]
GROUND_SPACE_TICK_LABELS = {
    "2D": r"$2D$",
    "2DpTDiff": r"$2D_{\Delta p_T}$",
    "3D": r"$3D_{\rm arc}$",
    "3D_chord": r"$3D_{\rm chord}$",
}
GROUND_SPACE_ROC_LABELS = {
    "3D": "3D",
    "3D_chord": "3D chord",
}

OT_SCORE_ORDER = ["score_min", "score_Qmin0_01", "score_Qmin0_1"]
OT_SCORE_STYLES = {
    "score_min": {"label": "minOT", "color": "#EE9B00", "marker": "s"},
    "score_Qmin0_01": {"label": "QminOT 1%", "color": "#0A9396", "marker": "o"},
    "score_Qmin0_1": {"label": "QminOT 10%", "color": "#9B2226", "marker": "^"},
}

ROC_METHOD_STYLES = {
    "ot_min": {"label": "{ground_space} minOT", "color": "#EE9B00"},
    "ot_qmin_1": {"label": "{ground_space} QminOT 1%", "color": "#0A9396"},
    "anomaly_knn": {"label": "{ground_space} OT + anomaly kNN", "color": "#9B2226"},
    "one_class_svm": {"label": "{ground_space} OT + One-class SVM", "color": "#031D44"},
}

ROC_AUC_TEXT_STYLES = {
    "ot_min": {"label": "{ground_space} minOT", "color": "#EE9B00"},
    "ot_qmin_1": {"label": "{ground_space} QminOT 1%", "color": "#0A9396"},
    "anomaly_knn": {"label": "{ground_space} OT + anomaly kNN", "color": "#9B2226"},
    "one_class_svm": {"label": "{ground_space} OT + One-class SVM", "color": "#031D44"},
}

SIC_ANNOTATION_LABELS = {
    "ot_min": "{ground_space} minOT",
    "ot_qmin_1": "{ground_space} QminOT 1%",
    "anomaly_knn": "{ground_space} OT + anomaly kNN",
    "one_class_svm": "{ground_space} OT + One-class SVM",
}


def configure_matplotlib():
    cache_root = Path(tempfile.gettempdir()) / "ground_space_comparison_cache"
    mpl_cache = cache_root / "mpl"
    xdg_cache = cache_root / "xdg"
    mpl_cache.mkdir(parents=True, exist_ok=True)
    xdg_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
    os.environ.setdefault("XDG_CACHE_HOME", str(xdg_cache))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.linewidth": 1.4,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
        }
    )
    return plt


def import_central_functions():
    module_path = ROOT / "functions" / "centralFunctions.py"
    spec = importlib.util.spec_from_file_location("centralFunctions", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n-events",
        type=int,
        default=2000,
        help="Which event-count result set to use. Default: 2000",
    )
    parser.add_argument(
        "--roc-ground-space",
        choices=["3D", "3D_chord"],
        default="3D",
        help="Ground space used for the ROC/SIC comparison figures. Default: 3D",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for the generated figures. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--roc-min-signal-efficiency",
        type=float,
        default=DEFAULT_ROC_MIN_SIGNAL_EFFICIENCY,
        help=(
            "Minimum signal efficiency shown in the background-rejection ROC panel. "
            "The same lower bound is used for the SIC panel. "
            f"Default: {DEFAULT_ROC_MIN_SIGNAL_EFFICIENCY}"
        ),
    )
    return parser.parse_args()


def sort_repeat_keys(mapping) -> list[str]:
    repeat_keys = [str(key) for key in mapping if str(key).startswith("repeat")]
    return sorted(repeat_keys, key=lambda key: int(key.replace("repeat", "")))


def load_ot_results(ground_space: str, n_events: int):
    path = ROOT / "results" / "OTresults" / (
        f"finalScoreDict_{ground_space}_nEvents{n_events}_nRepeat5.npz"
    )
    if not path.exists():
        raise FileNotFoundError(path)

    raw = np.load(path, allow_pickle=True)
    return {key: raw[key].item() for key in raw.files}


def compute_background_rejection(fpr_values):
    fpr_values = np.asarray(fpr_values, dtype=np.float64)
    regulated_fpr = np.maximum(fpr_values, BACKGROUND_REJECTION_FPR_FLOOR)
    return 1.0 / regulated_fpr


def compute_significance_improvement(fpr_values, tpr_values):
    fpr_values = np.asarray(fpr_values, dtype=np.float64)
    tpr_values = np.asarray(tpr_values, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return tpr_values / np.sqrt(fpr_values)


def summarize_repeat_metrics(repeat_entries):
    auc_values = []
    fpr_values = []
    tpr_values = []
    background_rejection_values = []
    significance_improvement_values = []

    for entry in repeat_entries:
        auc_values.append(float(entry["auc"]))
        fpr = np.asarray(entry["fpr"], dtype=np.float64)
        tpr = np.asarray(entry["tpr"], dtype=np.float64)
        fpr_values.append(fpr)
        tpr_values.append(tpr)
        background_rejection_values.append(compute_background_rejection(fpr))
        significance_improvement_values.append(
            compute_significance_improvement(fpr, tpr)
        )

    auc_values = np.asarray(auc_values, dtype=np.float64)
    fpr_values = np.asarray(fpr_values, dtype=np.float64)
    tpr_values = np.asarray(tpr_values, dtype=np.float64)
    background_rejection_values = np.asarray(
        background_rejection_values, dtype=np.float64
    )
    significance_improvement_values = np.asarray(
        significance_improvement_values, dtype=np.float64
    )
    finite_significance_mask = np.isfinite(significance_improvement_values)

    return {
        "auc_mean": float(np.mean(auc_values)),
        "auc_std": float(np.std(auc_values)),
        "fpr_mean": np.mean(fpr_values, axis=0),
        "fpr_std": np.std(fpr_values, axis=0),
        "tpr_mean": np.mean(tpr_values, axis=0),
        "background_rejection_mean": np.mean(background_rejection_values, axis=0),
        "background_rejection_std": np.std(background_rejection_values, axis=0),
        "significance_improvement_mean": np.mean(
            np.where(finite_significance_mask, significance_improvement_values, np.nan),
            axis=0,
        ),
        "significance_improvement_std": np.std(
            np.where(finite_significance_mask, significance_improvement_values, np.nan),
            axis=0,
        ),
    }


def build_ot_summaries(n_events: int):
    summaries = {}
    for ground_space in GROUND_SPACE_ORDER:
        ot_results = load_ot_results(ground_space, n_events)
        repeat_keys = sort_repeat_keys(ot_results)
        ground_space_summary = {}

        for signal_alias in SIG_ALIAS_LIST:
            roc_key = f"ROC_metric_{signal_alias}"
            signal_summary = {}
            for score_key in OT_SCORE_ORDER:
                repeat_entries = [
                    ot_results[repeat_key][roc_key][score_key] for repeat_key in repeat_keys
                ]
                signal_summary[score_key] = summarize_repeat_metrics(repeat_entries)
            ground_space_summary[signal_alias] = signal_summary
        summaries[ground_space] = ground_space_summary

    return summaries


def load_ml_json_summary(central_functions, path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    loaded = central_functions.loadJSONFile(str(path), NREPEAT=N_REPEAT)
    repeat_keys = sort_repeat_keys(loaded)
    summary = {}
    for signal_alias in SIG_ALIAS_LIST:
        roc_key = f"ROC_metric_{signal_alias}"
        repeat_entries = [loaded[repeat_key][roc_key] for repeat_key in repeat_keys]
        summary[signal_alias] = summarize_repeat_metrics(repeat_entries)
    return summary


def build_ml_summaries(central_functions, roc_ground_space: str, n_events: int):
    anomaly_path = ROOT / "results" / "JSON_Files" / (
        f"kNN_{roc_ground_space}_anomalyaug_N{n_events}.json"
    )
    svm_path = ROOT / "results" / "JSON_Files" / (
        f"OneClassSVM_{roc_ground_space}_N{n_events}.json"
    )
    return {
        "anomaly_knn": load_ml_json_summary(central_functions, anomaly_path),
        "one_class_svm": load_ml_json_summary(central_functions, svm_path),
    }


def compute_auc_ylim(ot_summaries):
    values = []
    for ground_space in GROUND_SPACE_ORDER:
        for signal_alias in SIG_ALIAS_LIST:
            for score_key in OT_SCORE_ORDER:
                summary = ot_summaries[ground_space][signal_alias][score_key]
                values.append(summary["auc_mean"] - summary["auc_std"])
                values.append(summary["auc_mean"] + summary["auc_std"])

    y_min = min(values)
    y_max = max(values)
    pad = max(0.02, 0.08 * (y_max - y_min))
    return max(0.0, y_min - pad), min(1.0, y_max + pad)


def save_figure(fig, stem: Path):
    pdf_path = stem.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    return (pdf_path,)


def format_roc_auc_text(
    label: str, mean_value: float, std_value: float, label_width: int
) -> str:
    return f"{label:<{label_width}}: {mean_value:>5.3f} ± {std_value:>5.3f}"


def format_signal_efficiency_tick(value: float, _position: int) -> str:
    if np.isclose(value, 0.0) or np.isclose(value, 1.0):
        return str(int(round(value)))
    return f"{value:.1f}"


def signal_efficiency_tick_formatter(panel_index: int):
    """Formatter for the shared signal-efficiency axis.

    Panels in the right-hand column start exactly on the boundary they share
    with their left neighbour, so their zero label is dropped to keep the two
    columns from printing tick labels on top of each other.
    """
    from matplotlib.ticker import FuncFormatter

    hide_zero = panel_index % PANEL_GRID_SHAPE[1] != 0

    def formatter(value: float, position: int) -> str:
        if hide_zero and np.isclose(value, 0.0):
            return ""
        return format_signal_efficiency_tick(value, position)

    return FuncFormatter(formatter)


def signal_panel_axes(axes):
    axes_flat = np.asarray(axes).ravel()
    for axis in axes_flat[len(SIG_ALIAS_LIST) :]:
        axis.set_visible(False)
    return axes_flat[: len(SIG_ALIAS_LIST)]


def create_signal_panel_figure(plt):
    """Build the signal-panel grid with the panels touching each other.

    The figure size is derived from the panel side length so that every axes
    region is exactly square, which keeps ``set_box_aspect(1)`` from
    reintroducing white space once ``wspace``/``hspace`` are set to zero.
    """
    n_rows, n_cols = PANEL_GRID_SHAPE
    fig_width = n_cols * PANEL_SIDE_INCHES + (
        PANEL_MARGIN_INCHES["left"] + PANEL_MARGIN_INCHES["right"]
    )
    fig_height = n_rows * PANEL_SIDE_INCHES + (
        PANEL_MARGIN_INCHES["bottom"] + PANEL_MARGIN_INCHES["top"]
    )

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height))
    fig.subplots_adjust(
        left=PANEL_MARGIN_INCHES["left"] / fig_width,
        right=1.0 - PANEL_MARGIN_INCHES["right"] / fig_width,
        bottom=PANEL_MARGIN_INCHES["bottom"] / fig_height,
        top=1.0 - PANEL_MARGIN_INCHES["top"] / fig_height,
        wspace=0.0,
        hspace=0.0,
    )
    return fig, signal_panel_axes(axes)


def is_top_row(panel_index: int) -> bool:
    return panel_index < PANEL_GRID_SHAPE[1]


def add_panel_signal_label(axis, signal_alias: str):
    """Draw the signal name inside the panel.

    With the panels touching there is no room for a title strip above each row,
    so the label lives in the top-right corner, clear of the cutoff line and
    annotation block.
    """
    axis.text(
        PANEL_LABEL_X,
        PANEL_LABEL_Y,
        SIG_LABELS[signal_alias],
        fontsize=PANEL_TITLE_FONTSIZE,
        ha="right",
        va="top",
        transform=axis.transAxes,
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.72,
            "pad": 0.15,
        },
        zorder=4,
    )


def style_signal_panel_axis(axis, panel_index: int, y_label: str):
    bottom_row = not is_top_row(panel_index)
    left_column = panel_index % PANEL_GRID_SHAPE[1] == 0

    if bottom_row:
        axis.set_xlabel(r"$\epsilon_S$", fontsize=PANEL_AXIS_LABEL_FONTSIZE)
    if left_column:
        axis.set_ylabel(y_label, fontsize=PANEL_AXIS_LABEL_FONTSIZE)

    axis.tick_params(
        axis="both",
        which="both",
        labelsize=PANEL_TICK_FONTSIZE,
        labelbottom=bottom_row,
        labelleft=left_column,
    )


def annotation_text_x(min_signal_efficiency: float) -> float:
    """Left edge of the annotation block in axes coordinates.

    The block starts to the right of the signal-efficiency cutoff line so that
    the two never sit on top of each other.
    """
    cutoff_position = min_signal_efficiency / PANEL_X_MAX
    return max(PANEL_TEXT_X, cutoff_position + PANEL_TEXT_CUTOFF_PAD)


def format_sic_annotation(
    label: str, max_sic: float, std_sic: float, tpr: float, label_width: int
) -> str:
    return f"{label:<{label_width}}: {max_sic:>5.3f} ± {std_sic:>5.3f} ({tpr:.2f})"


def add_sic_annotation(axis, entries, label_width: int, text_x: float):
    for index, (label, color, max_sic, std_sic, tpr) in enumerate(entries):
        axis.text(
            text_x,
            PANEL_TEXT_Y - index * PANEL_TEXT_LINE_STEP,
            format_sic_annotation(label, max_sic, std_sic, tpr, label_width),
            color=color,
            fontsize=PANEL_TEXT_FONTSIZE,
            ha="left",
            va="baseline",
            family="monospace",
            transform=axis.transAxes,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.72,
                "pad": 0.15,
            },
        )


def make_auc_figure(plt, ot_summaries, output_dir: Path, n_events: int):
    fig, axes = plt.subplots(1, len(SIG_ALIAS_LIST), figsize=(16.0, 4.9), sharey=True)
    if len(SIG_ALIAS_LIST) == 1:
        axes = [axes]

    x_positions = np.arange(len(GROUND_SPACE_ORDER))
    offsets = np.array([-0.20, 0.0, 0.20])
    y_limits = compute_auc_ylim(ot_summaries)

    legend_handles = []
    legend_labels = []

    for axis, signal_alias in zip(axes, SIG_ALIAS_LIST):
        for boundary in np.arange(len(GROUND_SPACE_ORDER) - 1) + 0.5:
            axis.axvline(
                boundary,
                color="#B8B8B8",
                linestyle=":",
                linewidth=1.2,
                zorder=0,
            )

        for offset, score_key in zip(offsets, OT_SCORE_ORDER):
            style = OT_SCORE_STYLES[score_key]
            mean_values = [
                ot_summaries[ground_space][signal_alias][score_key]["auc_mean"]
                for ground_space in GROUND_SPACE_ORDER
            ]
            std_values = [
                ot_summaries[ground_space][signal_alias][score_key]["auc_std"]
                for ground_space in GROUND_SPACE_ORDER
            ]

            handle = axis.errorbar(
                x_positions + offset,
                mean_values,
                yerr=std_values,
                fmt=style["marker"],
                color=style["color"],
                linestyle="none",
                markersize=3.0,
                elinewidth=1.2,
                capsize=3,
                capthick=1.2,
                zorder=3,
            )
            if not legend_handles:
                legend_handles.append(handle)
                legend_labels.append(style["label"])
            elif len(legend_handles) < len(OT_SCORE_ORDER):
                legend_handles.append(handle)
                legend_labels.append(style["label"])

        axis.grid(axis="y", linestyle=":", linewidth=1.0, alpha=0.18)
        axis.set_title(
            SIG_LABELS[signal_alias], fontsize=16, pad=8
        )
        axis.set_xticks(x_positions)
        axis.set_xticklabels(
            [GROUND_SPACE_TICK_LABELS[key] for key in GROUND_SPACE_ORDER],
            rotation=0,
            ha="center",
            fontsize=10,
        )
        axis.set_xlim(-0.50, len(GROUND_SPACE_ORDER) - 0.50)
        axis.set_ylim(*y_limits)
        axis.tick_params(
            axis="both", which="major", labelsize=12
        )
        axis.tick_params(axis="x", pad=7, length=0)

        for spine in axis.spines.values():
            spine.set_linewidth(1.4)

    axes[0].set_ylabel("AUC", fontsize=PANEL_AXIS_LABEL_FONTSIZE)
    fig.subplots_adjust(bottom=0.24, wspace=0.06)
    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.07),
        ncol=3,
        frameon=False,
        fontsize=14,
    )

    stem = output_dir / f"ground_space_comparison_auc_n{n_events}"
    saved_paths = save_figure(fig, stem)
    plt.close(fig)
    return saved_paths


def make_roc_figure(
    plt,
    ot_summaries,
    ml_summaries,
    output_dir: Path,
    roc_ground_space: str,
    n_events: int,
    min_signal_efficiency: float,
):
    if min_signal_efficiency < 0.0 or min_signal_efficiency >= 1.0:
        raise ValueError("--roc-min-signal-efficiency must be in [0, 1).")

    fig, axes = create_signal_panel_figure(plt)

    ground_space_label = GROUND_SPACE_ROC_LABELS[roc_ground_space]
    method_definitions = [
        ("ot_min", ot_summaries[roc_ground_space], "score_min"),
        ("ot_qmin_1", ot_summaries[roc_ground_space], "score_Qmin0_01"),
        ("anomaly_knn", ml_summaries["anomaly_knn"], None),
        ("one_class_svm", ml_summaries["one_class_svm"], None),
    ]
    y_tick_values = [10.0**exponent for exponent in range(0, 5)]
    text_x = annotation_text_x(min_signal_efficiency)
    auc_label_width = max(
        len(
            ROC_AUC_TEXT_STYLES[method_key]["label"].format(
                ground_space=ground_space_label
            )
        )
        for method_key, _, _ in method_definitions
    )

    for panel_index, (axis, signal_alias) in enumerate(zip(axes, SIG_ALIAS_LIST)):
        if min_signal_efficiency > 0.0:
            axis.axvline(
                min_signal_efficiency,
                color="#6E6E6E",
                linestyle="--",
                linewidth=ROC_CUTOFF_LINEWIDTH,
                alpha=0.72,
                zorder=1,
            )

        for method_key, summary_source, score_key in method_definitions:
            style = ROC_METHOD_STYLES[method_key]
            color = style["color"]

            if score_key is None:
                summary = summary_source[signal_alias]
            else:
                summary = summary_source[signal_alias][score_key]

            tpr = np.asarray(summary["tpr_mean"], dtype=np.float64)
            background_rejection = np.asarray(
                summary["background_rejection_mean"], dtype=np.float64
            )
            band = np.asarray(summary["background_rejection_std"], dtype=np.float64)
            signal_efficiency_mask = tpr >= min_signal_efficiency
            tpr = tpr[signal_efficiency_mask]
            background_rejection = background_rejection[signal_efficiency_mask]
            band = band[signal_efficiency_mask]

            lower = np.clip(
                background_rejection - band,
                1.0,
                1.0 / BACKGROUND_REJECTION_FPR_FLOOR,
            )
            upper = np.clip(
                background_rejection + band,
                1.0,
                1.0 / BACKGROUND_REJECTION_FPR_FLOOR,
            )

            axis.plot(
                tpr,
                background_rejection,
                color=color,
                linewidth=ROC_CENTER_LINEWIDTH,
                zorder=3,
            )
            axis.fill_between(
                tpr,
                lower,
                upper,
                color=color,
                alpha=0.18,
                edgecolor="none",
                linewidth=0,
                zorder=2,
            )

        auc_text_entries = [
            (
                {
                    "label": ROC_AUC_TEXT_STYLES["ot_min"]["label"].format(
                        ground_space=ground_space_label
                    ),
                    "color": ROC_AUC_TEXT_STYLES["ot_min"]["color"],
                },
                ot_summaries[roc_ground_space][signal_alias]["score_min"],
            ),
            (
                {
                    "label": ROC_AUC_TEXT_STYLES["ot_qmin_1"]["label"].format(
                        ground_space=ground_space_label
                    ),
                    "color": ROC_AUC_TEXT_STYLES["ot_qmin_1"]["color"],
                },
                ot_summaries[roc_ground_space][signal_alias]["score_Qmin0_01"],
            ),
            (
                {
                    "label": ROC_AUC_TEXT_STYLES["anomaly_knn"]["label"].format(
                        ground_space=ground_space_label
                    ),
                    "color": ROC_AUC_TEXT_STYLES["anomaly_knn"]["color"],
                },
                ml_summaries["anomaly_knn"][signal_alias],
            ),
            (
                {
                    "label": ROC_AUC_TEXT_STYLES["one_class_svm"]["label"].format(
                        ground_space=ground_space_label
                    ),
                    "color": ROC_AUC_TEXT_STYLES["one_class_svm"]["color"],
                },
                ml_summaries["one_class_svm"][signal_alias],
            ),
        ]
        for index, (text_style, summary) in enumerate(auc_text_entries):
            axis.text(
                text_x,
                PANEL_TEXT_Y - index * PANEL_TEXT_LINE_STEP,
                format_roc_auc_text(
                    text_style["label"],
                    summary["auc_mean"],
                    summary["auc_std"],
                    auc_label_width,
                ),
                color=text_style["color"],
                fontsize=PANEL_TEXT_FONTSIZE,
                ha="left",
                va="baseline",
                family="monospace",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.72,
                    "pad": 0.15,
                },
                transform=axis.transAxes,
            )

        add_panel_signal_label(axis, signal_alias)
        axis.set_xlim(0.0, PANEL_X_MAX)
        axis.set_ylim(1.0, 1.0 / BACKGROUND_REJECTION_FPR_FLOOR)
        axis.set_yscale("log")
        style_signal_panel_axis(axis, panel_index, r"$\epsilon_B^{-1}$")
        # Both rows end on a decade, so drop the label sitting exactly on the
        # boundary shared with the neighbouring row.
        axis.set_yticks(y_tick_values[1:] if is_top_row(panel_index) else y_tick_values[:-1])
        axis.xaxis.set_major_formatter(signal_efficiency_tick_formatter(panel_index))
        axis.grid(linestyle=":", linewidth=1.0, alpha=0.16)
        axis.set_box_aspect(1)

        for spine in axis.spines.values():
            spine.set_linewidth(1.4)

    stem = output_dir / f"ground_space_comparison_roc_{roc_ground_space}_n{n_events}"
    saved_paths = save_figure(fig, stem)
    plt.close(fig)
    return saved_paths


def make_sic_figure(
    plt,
    ot_summaries,
    ml_summaries,
    output_dir: Path,
    roc_ground_space: str,
    n_events: int,
    min_signal_efficiency: float,
):
    from matplotlib.ticker import MaxNLocator

    if min_signal_efficiency < 0.0 or min_signal_efficiency >= 1.0:
        raise ValueError("--roc-min-signal-efficiency must be in [0, 1).")

    fig, axes = create_signal_panel_figure(plt)

    ground_space_label = GROUND_SPACE_ROC_LABELS[roc_ground_space]
    method_definitions = [
        ("ot_min", ot_summaries[roc_ground_space], "score_min"),
        ("ot_qmin_1", ot_summaries[roc_ground_space], "score_Qmin0_01"),
        ("anomaly_knn", ml_summaries["anomaly_knn"], None),
        ("one_class_svm", ml_summaries["one_class_svm"], None),
    ]
    sic_label_width = max(
        len(SIC_ANNOTATION_LABELS[method_key].format(ground_space=ground_space_label))
        for method_key, _, _ in method_definitions
    )

    y_max = 0.0
    for _, summary_source, score_key in method_definitions:
        for signal_alias in SIG_ALIAS_LIST:
            if score_key is None:
                summary = summary_source[signal_alias]
            else:
                summary = summary_source[signal_alias][score_key]

            tpr = np.asarray(summary["tpr_mean"], dtype=np.float64)
            signal_efficiency_mask = tpr >= min_signal_efficiency
            sic = np.asarray(
                summary["significance_improvement_mean"], dtype=np.float64
            )[signal_efficiency_mask]
            band = np.asarray(
                summary["significance_improvement_std"], dtype=np.float64
            )[signal_efficiency_mask]
            upper = sic + band
            finite_upper = upper[np.isfinite(upper)]
            if finite_upper.size:
                y_max = max(y_max, float(np.max(finite_upper)))
    y_max = max(1.0, 1.42 * y_max)
    y_tick_values = [
        value
        for value in MaxNLocator(nbins=10, steps=[1, 2, 2.5, 5, 10]).tick_values(0.0, y_max)
        if 0.0 <= value <= y_max
    ]

    text_x = annotation_text_x(min_signal_efficiency)

    for panel_index, (axis, signal_alias) in enumerate(zip(axes, SIG_ALIAS_LIST)):
        if min_signal_efficiency > 0.0:
            axis.axvline(
                min_signal_efficiency,
                color="#6E6E6E",
                linestyle="--",
                linewidth=ROC_CUTOFF_LINEWIDTH,
                alpha=0.72,
                zorder=1,
            )

        annotation_entries = []
        for method_key, summary_source, score_key in method_definitions:
            style = ROC_METHOD_STYLES[method_key]
            color = style["color"]
            label = SIC_ANNOTATION_LABELS[method_key].format(
                ground_space=ground_space_label
            )

            if score_key is None:
                summary = summary_source[signal_alias]
            else:
                summary = summary_source[signal_alias][score_key]

            tpr = np.asarray(summary["tpr_mean"], dtype=np.float64)
            sic = np.asarray(
                summary["significance_improvement_mean"], dtype=np.float64
            )
            band = np.asarray(summary["significance_improvement_std"], dtype=np.float64)
            signal_efficiency_mask = tpr >= min_signal_efficiency
            tpr = tpr[signal_efficiency_mask]
            sic = sic[signal_efficiency_mask]
            band = band[signal_efficiency_mask]

            lower = np.maximum(sic - band, 0.0)
            upper = sic + band
            finite_mask = (
                np.isfinite(tpr)
                & np.isfinite(sic)
                & np.isfinite(lower)
                & np.isfinite(upper)
            )
            tpr = tpr[finite_mask]
            sic = sic[finite_mask]
            band = band[finite_mask]
            lower = lower[finite_mask]
            upper = upper[finite_mask]

            axis.plot(
                tpr,
                sic,
                color=color,
                linewidth=ROC_CENTER_LINEWIDTH,
                zorder=3,
            )
            axis.fill_between(
                tpr,
                lower,
                upper,
                color=color,
                alpha=0.18,
                edgecolor="none",
                linewidth=0,
                zorder=2,
            )

            if sic.size:
                max_index = int(np.argmax(sic))
                annotation_entries.append(
                    (
                        label,
                        color,
                        float(sic[max_index]),
                        float(band[max_index]),
                        float(tpr[max_index]),
                    )
                )

        add_sic_annotation(axis, annotation_entries, sic_label_width, text_x)

        add_panel_signal_label(axis, signal_alias)
        axis.set_xlim(0.0, PANEL_X_MAX)
        axis.set_ylim(0.0, y_max)
        style_signal_panel_axis(axis, panel_index, r"$\epsilon_S / \sqrt{\epsilon_B}$")
        # The zero tick of the top row lands exactly on the boundary shared with
        # the row below, so only the lower row labels it.
        axis.set_yticks(y_tick_values[1:] if is_top_row(panel_index) else y_tick_values)
        axis.xaxis.set_major_formatter(signal_efficiency_tick_formatter(panel_index))
        axis.grid(linestyle=":", linewidth=1.0, alpha=0.16)
        axis.set_box_aspect(1)

        for spine in axis.spines.values():
            spine.set_linewidth(1.4)

    stem = output_dir / f"ground_space_comparison_sic_{roc_ground_space}_n{n_events}"
    saved_paths = save_figure(fig, stem)
    plt.close(fig)
    return saved_paths


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plt = configure_matplotlib()
    central_functions = import_central_functions()

    ot_summaries = build_ot_summaries(args.n_events)
    ml_summaries = build_ml_summaries(
        central_functions=central_functions,
        roc_ground_space=args.roc_ground_space,
        n_events=args.n_events,
    )

    auc_paths = make_auc_figure(
        plt=plt,
        ot_summaries=ot_summaries,
        output_dir=args.output_dir,
        n_events=args.n_events,
    )
    roc_paths = make_roc_figure(
        plt=plt,
        ot_summaries=ot_summaries,
        ml_summaries=ml_summaries,
        output_dir=args.output_dir,
        roc_ground_space=args.roc_ground_space,
        n_events=args.n_events,
        min_signal_efficiency=args.roc_min_signal_efficiency,
    )
    sic_paths = make_sic_figure(
        plt=plt,
        ot_summaries=ot_summaries,
        ml_summaries=ml_summaries,
        output_dir=args.output_dir,
        roc_ground_space=args.roc_ground_space,
        n_events=args.n_events,
        min_signal_efficiency=args.roc_min_signal_efficiency,
    )

    for path in (*auc_paths, *roc_paths, *sic_paths):
        print(f"[saved] {path}")


if __name__ == "__main__":
    main()
