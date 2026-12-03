#!/usr/bin/env python3
"""
Generate the kNN+OT classification table for the paper.

The table uses only the classification JSON outputs in
``results/JSON_Files``. The 2D-planed columns are retained
from the previous paper table because those runs were not regenerated with the
new ground-space sweep.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    ROOT / "paperPlots" / "Tables" / "kNNOT_classification_table.tex"
)

MAX_ERROR_DECIMALS = 8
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

GROUND_SPACE_PATTERNS = {
    "2D": "results/JSON_Files/kNN_distance_matrix_2D_N{n}.json",
    "2DpTDiff": (
        "results/JSON_Files/"
        "kNN_distance_matrix_2DpTDiff_N{n}.json"
    ),
    "3D": "results/JSON_Files/kNN_distance_matrix_3D_N{n}.json",
    "3D_chord": (
        "results/JSON_Files/"
        "kNN_distance_matrix_3D_chord_N{n}.json"
    ),
}

DISPLAY_COLUMN_ORDER = [
    "2D",
    "2DpTDiff",
    "2D_planed_low",
    "2D_planed_high",
    "3D",
    "3D_chord",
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


PLANED_RESULTS = {
    "2D_planed_low": {
        "auc": {
            "sig_A": MetricValue(0.7974, 0.008994),
            "sig_h0": MetricValue(0.6761, 0.03569),
            "sig_hch": MetricValue(0.6071, 0.02694),
            "sig_LQ": MetricValue(0.7469, 0.02149),
        },
        "fprInv03": {
            "sig_A": MetricValue(32.51, 6.754),
            "sig_h0": MetricValue(7.728, 2.137),
            "sig_hch": MetricValue(5.751, 1.537),
            "sig_LQ": MetricValue(11.44, 2.975),
        },
        "SI03": {
            "sig_A": MetricValue(1.699, 0.1716),
            "sig_h0": MetricValue(0.8266, 0.1075),
            "sig_hch": MetricValue(0.7138, 0.08855),
            "sig_LQ": MetricValue(1.005, 0.1321),
        },
        "maxF1": {
            "sig_A": MetricValue(0.7487, 0.01468, 0.86),
            "sig_h0": MetricValue(0.6883, 0.01781, 0.89),
            "sig_hch": MetricValue(0.6676, 0.01645, 0.98),
            "sig_LQ": MetricValue(0.7226, 0.01706, 0.83),
        },
        "maxSI": {
            "sig_A": MetricValue(1.882, 0.4661, 0.25),
            "sig_h0": MetricValue(1.086, 0.08949, 0.69),
            "sig_hch": MetricValue(1.003, 0.005958, 0.98),
            "sig_LQ": MetricValue(1.256, 0.04621, 0.67),
        },
    },
    "2D_planed_high": {
        "auc": {
            "sig_A": MetricValue(0.7989, 0.02231),
            "sig_h0": MetricValue(0.5829, 0.02124),
            "sig_hch": MetricValue(0.6203, 0.03418),
            "sig_LQ": MetricValue(0.5285, 0.01536),
        },
        "fprInv03": {
            "sig_A": MetricValue(27.24, 14.05),
            "sig_h0": MetricValue(4.955, 0.6116),
            "sig_hch": MetricValue(6.297, 1.55),
            "sig_LQ": MetricValue(3.856, 0.5763),
        },
        "SI03": {
            "sig_A": MetricValue(1.513, 0.3905),
            "sig_h0": MetricValue(0.6663, 0.04145),
            "sig_hch": MetricValue(0.7468, 0.09285),
            "sig_LQ": MetricValue(0.5873, 0.04454),
        },
        "maxF1": {
            "sig_A": MetricValue(0.7425, 0.01830, 0.77),
            "sig_h0": MetricValue(0.6689, 0.01104, 0.99),
            "sig_hch": MetricValue(0.6728, 0.01939, 0.92),
            "sig_LQ": MetricValue(0.6672, 0.01574, 0.99),
        },
        "maxSI": {
            "sig_A": MetricValue(1.711, 0.4545, 0.40),
            "sig_h0": MetricValue(1.005, 0.01142, 0.99),
            "sig_hch": MetricValue(1.021, 0.03324, 0.90),
            "sig_LQ": MetricValue(1.002, 0.005666, 0.99),
        },
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n-events",
        type=int,
        default=2000,
        help="Event-count result set to use. Default: 2000",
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


def normalize_repeat_signal_structure(data):
    if not data:
        raise ValueError("Result JSON is empty.")

    top_key = next(iter(data))
    if str(top_key).startswith("repeat"):
        return data

    if str(top_key).startswith("sig_"):
        first_signal = next(iter(data.values()))
        repeat_keys = sort_repeat_keys(first_signal)
        return {
            repeat: {signal_alias: data[signal_alias][repeat] for signal_alias in data}
            for repeat in repeat_keys
        }

    raise ValueError(f"Unrecognized JSON structure with top-level key '{top_key}'.")


def load_json(path: Path):
    with path.open() as handle:
        return normalize_repeat_signal_structure(json.load(handle))


def get_signal_entry(repeat_entry, signal_alias: str):
    if signal_alias in repeat_entry:
        return repeat_entry[signal_alias]

    roc_key = f"ROC_metric_{signal_alias}"
    if roc_key in repeat_entry:
        return repeat_entry[roc_key]

    raise KeyError(f"Could not find signal alias '{signal_alias}' in repeat entry.")


def extract_metric(entry, metric_name: str):
    if isinstance(entry, dict):
        raw_value = entry[metric_name]
    else:
        raw_value = entry[METRIC_INDEX[metric_name]]

    if isinstance(raw_value, list):
        return [float(value) if value is not None else math.nan for value in raw_value]

    return float(raw_value)


def mean_and_std(values: list[float]) -> tuple[float, float]:
    finite_values = [value for value in values if math.isfinite(value)]
    if not finite_values:
        raise ValueError("Cannot summarize a list with no finite values.")

    mean_value = sum(finite_values) / len(finite_values)
    variance = sum((value - mean_value) ** 2 for value in finite_values) / len(
        finite_values
    )
    return mean_value, math.sqrt(variance)


def nearest_index(values: list[float], target: float) -> int:
    return min(range(len(values)), key=lambda index: abs(values[index] - target))


def summarize_curve_at_tpr(data, signal_alias: str, metric_name: str, target_tpr: float):
    repeat_keys = sort_repeat_keys(data)
    first_entry = get_signal_entry(data[repeat_keys[0]], signal_alias)
    tpr_values = extract_metric(first_entry, "tpr")
    target_index = nearest_index(tpr_values, target_tpr)

    values = []
    for repeat_key in repeat_keys:
        entry = get_signal_entry(data[repeat_key], signal_alias)
        curve = extract_metric(entry, metric_name)
        values.append(curve[target_index])

    mean_value, std_value = mean_and_std(values)
    return MetricValue(mean_value, std_value)


def summarize_auc(data, signal_alias: str) -> MetricValue:
    values = []
    for repeat_key in sort_repeat_keys(data):
        entry = get_signal_entry(data[repeat_key], signal_alias)
        values.append(extract_metric(entry, "auc"))

    mean_value, std_value = mean_and_std(values)
    return MetricValue(mean_value, std_value)


def summarize_max_curve(data, signal_alias: str, metric_name: str, min_tpr: float):
    repeat_keys = sort_repeat_keys(data)
    first_entry = get_signal_entry(data[repeat_keys[0]], signal_alias)
    tpr_values = extract_metric(first_entry, "tpr")

    curves = []
    for repeat_key in repeat_keys:
        entry = get_signal_entry(data[repeat_key], signal_alias)
        curves.append(extract_metric(entry, metric_name))

    mean_values = []
    std_values = []
    for point_index in range(len(tpr_values)):
        point_values = [curve[point_index] for curve in curves]
        mean_value, std_value = mean_and_std(point_values)
        mean_values.append(mean_value)
        std_values.append(std_value)

    candidate_indexes = [
        index
        for index, tpr_value in enumerate(tpr_values)
        if tpr_value >= min_tpr and math.isfinite(mean_values[index])
    ]
    if not candidate_indexes:
        raise ValueError(
            f"No finite {metric_name} values found with signal efficiency >= {min_tpr}."
        )

    best_index = max(candidate_indexes, key=lambda index: mean_values[index])
    return MetricValue(
        mean_values[best_index],
        std_values[best_index],
        tpr_values[best_index],
    )


def summarize_classification_json(path: Path, min_signal_efficiency: float):
    data = load_json(path)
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


def collect_results(n_events: int, min_signal_efficiency: float):
    results = {}
    sources = {}

    for ground_space, pattern in GROUND_SPACE_PATTERNS.items():
        path = ROOT / pattern.format(n=n_events)
        if not path.exists():
            raise FileNotFoundError(path)
        results[ground_space] = summarize_classification_json(path, min_signal_efficiency)
        sources[ground_space] = path

    for planed_key, planed_results in PLANED_RESULTS.items():
        results[planed_key] = planed_results

    return results, sources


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


def render_table(results, sources, n_events: int, sig_figs: int, min_signal_efficiency: float):
    source_lines = [
        "% Auto-generated by paperPlots/"
        "make_knn_classification_table.py",
        "% Classification JSON sources:",
    ]
    for ground_space in GROUND_SPACE_PATTERNS:
        source_lines.append(f"% - {ground_space}: {sources[ground_space].relative_to(ROOT)}")
    source_lines.append(
        "% - 2D planed columns: retained from the previous table, including Max SI"
    )

    lines = [
        *source_lines,
        r"\begin{table}[ht]",
        r"    \centering",
        r"    \resizebox{\textwidth}{!}{%",
        r"    \begin{tabular}{c c|c|c|c c|c|c|}",
        r"    && \multicolumn{6}{c|}{OT+kNN classification performance} \\",
        (
            r"    && 2D & 2D$_{\Delta p_T}$ & "
            r"\multicolumn{2}{c|}{2D planed total $p_{\rm T}$ (GeV)} & "
            r"3D$_{\rm arc}$ & 3D$_{\rm chord}$ \\"
        ),
        (
            r"    && & & $p_{\rm T} \in (50,100)$ & "
            r"$p_{\rm T} \in (500,1000)$ & & \\"
        ),
        r"    \hline",
    ]

    for metric_key, metric_label in METRIC_ROWS:
        lines.extend(render_metric_block(results, metric_key, metric_label, sig_figs))

    lines.extend(
        [
            r"    \end{tabular}}",
            r"    \caption{",
            (
                rf"    Classification performance of the kNN+OT method for background "
                rf"against each signal model using $N={n_events}$ events per class. "
                r"The performance metrics considered are the area under the ROC curve "
                r"(AUC), inverse background efficiency rate "
                r"($\epsilon_b^{-1}$), and significance improvement (SI), where the "
                r"latter two are reported at a signal efficiency rate of "
                r"$\epsilon_s = 0.3$. We also report the maximum SI and F1 values "
                r"and their corresponding $\epsilon_s$ values. For the non-planed "
                r"columns, the maximum SI is "
                rf"computed over $\epsilon_s \in [{min_signal_efficiency:g}, 1]$"
                r". The 2D planed total "
                r"$p_{\rm T}$ columns retain the previously reported representative "
                r"low and high total-$p_{\rm T}$ ranges. "
                r"Each entry is quoted as mean(error), where the mean is taken over "
                r"five independent repeats and the digits in parentheses give the "
                r"corresponding "
                r"standard deviation in units of the last digit of the mean, so that "
                r"$0.738(5)$ denotes $0.738 \pm 0.005$ and $150(73)$ denotes "
                r"$150 \pm 73$. Bold entries mark the best-performing ground space "
                r"for each metric and signal."
            ),
            r"    }",
            r"    \label{tab:kNNOT_classification}",
            r"\end{table}",
            "",
        ]
    )

    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if args.sig_figs <= 0:
        raise ValueError("--sig-figs must be positive.")
    if not 0.0 <= args.min_signal_efficiency <= 1.0:
        raise ValueError("--min-signal-efficiency must be in [0, 1].")

    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    results, sources = collect_results(args.n_events, args.min_signal_efficiency)
    table_text = render_table(
        results,
        sources,
        n_events=args.n_events,
        sig_figs=args.sig_figs,
        min_signal_efficiency=args.min_signal_efficiency,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(table_text)

    print(f"Wrote {output_path}")
    print("Classification JSON sources:")
    for ground_space in GROUND_SPACE_PATTERNS:
        print(f"  {ground_space}: {sources[ground_space].relative_to(ROOT)}")


if __name__ == "__main__":
    main()
