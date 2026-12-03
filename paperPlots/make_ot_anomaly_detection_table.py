#!/usr/bin/env python3
"""
Generate a paper table comparing 3D OT-only and OT+ML anomaly detection.

Default sources:
  - results/OTresults/finalScoreDict_3D_nEvents2000_nRepeat5.npz
  - results/JSON_Files/kNN_3D_anomalyaug_N2000.json
  - results/JSON_Files/OneClassSVM_3D_N2000.json
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    ROOT / "paperPlots" / "Tables" / "ot_anomaly_detection_table.tex"
)

N_REPEAT = 5
MAX_ERROR_DECIMALS = 8
ANOMALY_KNN_K = 17
ONE_CLASS_SVM_NU = 0.2
ONE_CLASS_SVM_GAMMA = 0.55
SIG_ALIAS_LIST = ["sig_A", "sig_h0", "sig_hch", "sig_LQ"]
SIG_LABELS = {
    "sig_A": r"$A$",
    "sig_h0": r"$h^0$",
    "sig_hch": r"$h^\pm$",
    "sig_LQ": r"$LQ$",
}

METRIC_INDEX = {
    "auc": 0,
    "fpr": 1,
    "tpr": 2,
    "SI": 3,
    "fprInv": 4,
    "F1": 5,
}

OT_SCORE_KEYS = {
    "ot_min": "score_min",
    "ot_qmin_1": "score_Qmin0_01",
}

DISPLAY_COLUMN_ORDER = [
    "ot_min",
    "ot_qmin_1",
    "anomaly_knn",
    "one_class_svm",
]

METRIC_ROWS = [
    ("auc", "AUC"),
    ("fprInv03", r"$\epsilon_b^{-1}$ $(\epsilon_s = 0.3)$"),
    ("SI03", r"SI $(\epsilon_s = 0.3)$"),
    ("maxF1", r"Max F1 $(\epsilon_s)$"),
    ("maxSI", r"Max SI $(\epsilon_s)$"),
]


@dataclass(frozen=True)
class MetricValue:
    mean: float
    std: float
    signal_efficiency: float | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ground-space",
        choices=["3D", "3D_chord"],
        default="3D",
        help="3D ground-space result set to use. Default: 3D",
    )
    parser.add_argument(
        "--n-events",
        type=int,
        default=2000,
        help="Event-count result set to use. Default: 2000",
    )
    parser.add_argument(
        "--n-repeat",
        type=int,
        default=N_REPEAT,
        help="Number of repeats in the result files. Default: 5",
    )
    parser.add_argument(
        "--sig-figs",
        type=int,
        default=3,
        help="Significant figures used in the rendered table. Default: 3",
    )
    parser.add_argument(
        "--min-signal-efficiency",
        type=float,
        default=0.1,
        help="Minimum signal efficiency used when extracting max SI. Default: 0.1",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output .tex path. Default: {DEFAULT_OUTPUT}",
    )
    return parser.parse_args()


def sort_repeat_keys(mapping) -> list[str]:
    repeat_keys = [str(key) for key in mapping if str(key).startswith("repeat")]
    return sorted(repeat_keys, key=lambda key: int(key.replace("repeat", "")))


def to_numeric_array(raw_value):
    if isinstance(raw_value, np.ma.MaskedArray):
        return np.asarray(np.ma.filled(raw_value, np.nan), dtype=np.float64)

    if isinstance(raw_value, (list, tuple)):
        raw_value = [math.nan if value is None else value for value in raw_value]

    return np.asarray(raw_value, dtype=np.float64)


def extract_metric(entry, metric_name: str):
    if isinstance(entry, dict):
        raw_value = entry[metric_name]
    else:
        raw_value = entry[METRIC_INDEX[metric_name]]

    values = to_numeric_array(raw_value)
    if values.ndim == 0:
        return float(values)

    return values


def mean_and_std(values) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        raise ValueError("Cannot summarize a list with no finite values.")

    return float(np.mean(finite_values)), float(np.std(finite_values))


def nearest_index(values, target: float) -> int:
    values = np.asarray(values, dtype=np.float64)
    return int(np.argmin(np.abs(values - target)))


def summarize_auc(data, signal_alias: str) -> MetricValue:
    values = []
    for repeat_key in sort_repeat_keys(data):
        values.append(extract_metric(data[repeat_key][signal_alias], "auc"))

    mean_value, std_value = mean_and_std(values)
    return MetricValue(mean_value, std_value)


def summarize_curve_at_tpr(data, signal_alias: str, metric_name: str, target_tpr: float):
    repeat_keys = sort_repeat_keys(data)
    tpr_values = extract_metric(data[repeat_keys[0]][signal_alias], "tpr")
    target_index = nearest_index(tpr_values, target_tpr)

    values = []
    for repeat_key in repeat_keys:
        curve = extract_metric(data[repeat_key][signal_alias], metric_name)
        values.append(curve[target_index])

    mean_value, std_value = mean_and_std(values)
    return MetricValue(mean_value, std_value)


def summarize_max_curve(data, signal_alias: str, metric_name: str, min_tpr: float):
    repeat_keys = sort_repeat_keys(data)
    tpr_values = extract_metric(data[repeat_keys[0]][signal_alias], "tpr")
    curves = np.asarray(
        [
            extract_metric(data[repeat_key][signal_alias], metric_name)
            for repeat_key in repeat_keys
        ],
        dtype=np.float64,
    )

    mean_values = np.nanmean(curves, axis=0)
    std_values = np.nanstd(curves, axis=0)
    candidate_mask = (np.asarray(tpr_values) >= min_tpr) & np.isfinite(mean_values)
    candidate_indexes = np.flatnonzero(candidate_mask)
    if candidate_indexes.size == 0:
        raise ValueError(
            f"No finite {metric_name} values found with signal efficiency >= {min_tpr}."
        )

    best_index = int(candidate_indexes[np.argmax(mean_values[candidate_indexes])])
    return MetricValue(
        float(mean_values[best_index]),
        float(std_values[best_index]),
        float(tpr_values[best_index]),
    )


def summarize_method(data, min_signal_efficiency: float):
    results = {}
    for signal_alias in SIG_ALIAS_LIST:
        results.setdefault("auc", {})[signal_alias] = summarize_auc(data, signal_alias)
        results.setdefault("fprInv03", {})[signal_alias] = summarize_curve_at_tpr(
            data, signal_alias, "fprInv", 0.3
        )
        results.setdefault("SI03", {})[signal_alias] = summarize_curve_at_tpr(
            data, signal_alias, "SI", 0.3
        )
        results.setdefault("maxF1", {})[signal_alias] = summarize_max_curve(
            data, signal_alias, "F1", 0.0
        )
        results.setdefault("maxSI", {})[signal_alias] = summarize_max_curve(
            data, signal_alias, "SI", min_signal_efficiency
        )

    return results


def load_ot_npz_method(path: Path, score_key: str):
    raw = np.load(path, allow_pickle=True)
    loaded = {key: raw[key].item() for key in raw.files if str(key).startswith("repeat")}

    data = {}
    for repeat_key in sort_repeat_keys(loaded):
        data[repeat_key] = {}
        for signal_alias in SIG_ALIAS_LIST:
            roc_key = f"ROC_metric_{signal_alias}"
            data[repeat_key][signal_alias] = loaded[repeat_key][roc_key][score_key]

    return data


def normalize_json_structure(raw_data):
    if not raw_data:
        raise ValueError("Result JSON is empty.")

    top_key = next(iter(raw_data))
    if str(top_key).startswith("repeat"):
        return raw_data

    if str(top_key).startswith("sig_"):
        first_signal = next(iter(raw_data.values()))
        repeat_keys = sort_repeat_keys(first_signal)
        return {
            repeat: {
                signal_alias: raw_data[signal_alias][repeat]
                for signal_alias in raw_data
            }
            for repeat in repeat_keys
        }

    raise ValueError(f"Unrecognized JSON structure with top-level key '{top_key}'.")


def load_ml_json(path: Path):
    with path.open() as handle:
        return normalize_json_structure(json.load(handle))


def source_paths(ground_space: str, n_events: int):
    return {
        "ot": ROOT
        / "results"
        / "OTresults"
        / f"finalScoreDict_{ground_space}_nEvents{n_events}_nRepeat5.npz",
        "anomaly_knn": ROOT
        / "results"
        / "JSON_Files"
        / f"kNN_{ground_space}_anomalyaug_N{n_events}.json",
        "one_class_svm": ROOT
        / "results"
        / "JSON_Files"
        / f"OneClassSVM_{ground_space}_N{n_events}.json",
    }


def collect_results(ground_space: str, n_events: int, min_signal_efficiency: float):
    paths = source_paths(ground_space, n_events)
    for source_path in paths.values():
        if not source_path.exists():
            raise FileNotFoundError(source_path)

    raw_data = {
        "ot_min": load_ot_npz_method(paths["ot"], OT_SCORE_KEYS["ot_min"]),
        "ot_qmin_1": load_ot_npz_method(paths["ot"], OT_SCORE_KEYS["ot_qmin_1"]),
        "anomaly_knn": load_ml_json(paths["anomaly_knn"]),
        "one_class_svm": load_ml_json(paths["one_class_svm"]),
    }

    results = {
        method_key: summarize_method(method_data, min_signal_efficiency)
        for method_key, method_data in raw_data.items()
    }
    return results, paths


def last_place_exponent(value: float, sig_figs: int) -> int:
    """Base-10 exponent of the last digit kept when rendering at ``sig_figs``."""
    if not math.isfinite(value):
        raise ValueError(f"Cannot format non-finite value: {value}")
    if value == 0:
        return -(sig_figs - 1)

    return math.floor(math.log10(abs(value))) - sig_figs + 1


def format_mean_with_error(mean: float, std: float, sig_figs: int) -> str:
    """Render ``mean(std)`` with the error in units of the last quoted digit."""
    if not math.isfinite(std):
        raise ValueError(f"Cannot format non-finite error: {std}")

    exponent = last_place_exponent(mean, sig_figs)
    # Keep at least one significant digit of the error inside the parentheses.
    while std > 0 and exponent > -MAX_ERROR_DECIMALS and round(std * 10.0**-exponent) < 1:
        exponent -= 1

    if exponent <= 0:
        mean_text = f"{mean:.{-exponent}f}"
    else:
        step = 10.0**exponent
        mean_text = f"{round(mean / step) * step:.0f}"

    return f"{mean_text}({round(std * 10.0**-exponent)})"


def format_signal_efficiency(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError(f"Cannot format non-finite value: {value}")
    return f"{value:.2f}"


def format_cell(value: MetricValue, sig_figs: int, bold: bool) -> str:
    rendered = format_mean_with_error(value.mean, value.std, sig_figs)
    if bold:
        rendered = rf"\textbf{{{rendered}}}"
    if value.signal_efficiency is not None:
        efficiency = format_signal_efficiency(value.signal_efficiency)
        rendered = rf"{rendered} $(\epsilon_s = {efficiency})$"
    return rendered


def multiline_method_header(title: str, hyperparameters: str) -> str:
    return (
        r"\begin{tabular}[t]{@{}c@{}}"
        + title
        + r"\\[2pt]"
        + r"{\scriptsize $"
        + hyperparameters
        + r"$}"
        + r"\end{tabular}"
    )


def method_labels(ground_space: str):
    if ground_space == "3D":
        ground_label = "3D"
        ground_tex = "3D"
    else:
        ground_label = "3D chord"
        ground_tex = r"3D$_{\rm chord}$"

    labels = {
        "ot_min": rf"{ground_tex} minOT",
        "ot_qmin_1": rf"{ground_tex} QminOT$_{{1\%}}$",
        "anomaly_knn": rf"{ground_tex} OT + anomaly kNN",
        "one_class_svm": rf"{ground_tex} OT + one-class SVM",
    }
    if ground_space == "3D":
        labels["anomaly_knn"] = multiline_method_header(
            labels["anomaly_knn"], rf"k={ANOMALY_KNN_K}"
        )
        labels["one_class_svm"] = multiline_method_header(
            labels["one_class_svm"],
            rf"\nu={ONE_CLASS_SVM_NU},\ \gamma={ONE_CLASS_SVM_GAMMA}",
        )

    return labels, ground_label


def render_metric_block(results, metric_key: str, metric_label: str, sig_figs: int):
    lines = []
    for signal_index, signal_alias in enumerate(SIG_ALIAS_LIST):
        metric_values = [
            results[column_key][metric_key][signal_alias]
            for column_key in DISPLAY_COLUMN_ORDER
        ]
        best_mean = max(value.mean for value in metric_values)
        metric_label_cell = (
            rf"\multirow{{4}}{{4em}}{{{metric_label}}}"
            if signal_index == 0
            else ""
        )
        cells = [metric_label_cell, SIG_LABELS[signal_alias]]

        for value in metric_values:
            bold = math.isclose(value.mean, best_mean, rel_tol=1e-12, abs_tol=1e-12)
            cells.append(format_cell(value, sig_figs, bold))

        lines.append("    " + " & ".join(cells) + r" \\")

    lines.append(r"    \hline")
    return lines


def render_table(
    results,
    paths,
    ground_space: str,
    n_events: int,
    sig_figs: int,
    min_signal_efficiency: float,
):
    labels, ground_label = method_labels(ground_space)
    header_labels = [labels[column_key] for column_key in DISPLAY_COLUMN_ORDER]
    header_labels[0] = r"\rule{0pt}{3ex}" + header_labels[0]
    source_lines = [
        "% Auto-generated by paperPlots/"
        "make_ot_anomaly_detection_table.py",
        "% Sources:",
        f"% - OT-only: {paths['ot'].relative_to(ROOT)}",
        f"% - anomaly kNN: {paths['anomaly_knn'].relative_to(ROOT)}",
        f"% - One-class SVM: {paths['one_class_svm'].relative_to(ROOT)}",
    ]

    lines = [
        *source_lines,
        r"\begin{table}[ht]",
        r"    \centering",
        r"    \resizebox{\textwidth}{!}{%",
        r"    \begin{tabular}{c c|c|c|c|c|}",
        rf"    && \multicolumn{{4}}{{c|}}{{{ground_label} OT anomaly-detection performance}} \\",
        r"    \cline{3-6}",
        r"    && \multicolumn{2}{c|}{OT-only methods} & \multicolumn{2}{c|}{OT+ML methods} \\",
        r"    \cline{3-6}",
        "    && " + " & ".join(header_labels) + r" \\",
        r"    \hline",
    ]

    for metric_key, metric_label in METRIC_ROWS:
        lines.extend(render_metric_block(results, metric_key, metric_label, sig_figs))

    caption_ground_label = "3D arc" if ground_space == "3D" else ground_label
    caption_lines = [
        (
            f"    Anomaly-detection performance of the OT-only and OT+ML methods "
            f"for the {caption_ground_label} ground space with $N={n_events}$ "
            "reference events."
        ),
        (
            r"    The performance metrics are the area under the ROC curve (AUC), "
            r"the inverse background efficiency ($\epsilon_b^{-1}$), and the "
            r"significance improvement (SI), where the latter two are quoted at "
            r"$\epsilon_s = 0.3$."
        ),
        (
            r"    We also report the maximum F1 and SI values, together with the "
            r"signal efficiency at which each maximum occurs; the maximum SI is "
            rf"taken over $\epsilon_s \in [{min_signal_efficiency:g}, 1]$."
        ),
    ]
    if ground_space == "3D":
        caption_lines.append(
            rf"    The OT+ML hyperparameters are fixed across all repeats at "
            rf"$k={ANOMALY_KNN_K}$ for anomaly kNN and "
            rf"$\nu={ONE_CLASS_SVM_NU}$, $\gamma={ONE_CLASS_SVM_GAMMA}$ for "
            r"one-class SVM."
        )
    caption_lines.extend(
        [
            (
                r"    Each entry is quoted as mean(error): the mean is taken over "
                + f"five independent repeats of $"
                + f"{n_events}$ test events, and the "
                r"digits in parentheses give the corresponding standard deviation "
                r"in units of the last digit of the mean."
            ),
            r"    Bold entries mark the best-performing method for each metric and signal.",
        ]
    )

    lines.extend(
        [
            r"    \end{tabular}}",
            r"    \caption{",
            *caption_lines,
            r"    }",
            r"    \label{tab:OT_anomaly_detection_comparison}",
            r"\end{table}",
            "",
        ]
    )

    return "\n".join(lines)


def print_console_summary(results, sig_figs: int):
    print("AUC summary:")
    for signal_alias in SIG_ALIAS_LIST:
        rendered = []
        for method_key in DISPLAY_COLUMN_ORDER:
            value = results[method_key]["auc"][signal_alias]
            rendered.append(
                f"{method_key}={format_mean_with_error(value.mean, value.std, sig_figs)}"
            )
        print(f"  {signal_alias}: " + ", ".join(rendered))


def main() -> None:
    args = parse_args()
    if args.n_repeat != N_REPEAT:
        raise ValueError("Only n-repeat=5 result naming is currently supported.")
    if args.sig_figs <= 0:
        raise ValueError("--sig-figs must be positive.")
    if not 0.0 <= args.min_signal_efficiency <= 1.0:
        raise ValueError("--min-signal-efficiency must be in [0, 1].")

    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    results, paths = collect_results(
        args.ground_space, args.n_events, args.min_signal_efficiency
    )
    table_text = render_table(
        results,
        paths,
        ground_space=args.ground_space,
        n_events=args.n_events,
        sig_figs=args.sig_figs,
        min_signal_efficiency=args.min_signal_efficiency,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(table_text)

    print(f"Wrote {output_path}")
    print("Sources:")
    for source_name, source_path in paths.items():
        print(f"  {source_name}: {source_path.relative_to(ROOT)}")
    print_console_summary(results, args.sig_figs)


if __name__ == "__main__":
    main()
