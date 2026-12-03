#!/usr/bin/env python3
"""
Benchmark per-pair OT computation time for the paper timing section.

This script times the single-pair OT solve used by the distance-matrix
generation code. Imports, HDF5 loading, event sampling, warmup calls, and output
writing are kept outside the measured region.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import ot


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_JSON = ROOT / "results" / "JSON_Files" / "ot_timing_results.json"
DEFAULT_OUTPUT_TEX = (
    ROOT / "paperPlots" / "Tables" / "ot_timing_table.tex"
)


def configure_import_cache() -> None:
    cache_root = Path(tempfile.gettempdir()) / "ot_timing_cache"
    mpl_cache = cache_root / "mpl"
    xdg_cache = cache_root / "xdg"
    mpl_cache.mkdir(parents=True, exist_ok=True)
    xdg_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
    os.environ.setdefault("XDG_CACHE_HOME", str(xdg_cache))


configure_import_cache()
sys.path.insert(0, str(ROOT / "functions"))
import centralFunctions as cf  # noqa: E402


@dataclass(frozen=True)
class GroundSpaceConfig:
    key: str
    label: str
    cost_scheme: str
    ot_scheme: dict[str, bool]
    kwargs: dict[str, float] = field(default_factory=dict)


GROUND_SPACE_CONFIGS = [
    GroundSpaceConfig(
        key="2D",
        label=r"$2D$",
        cost_scheme="2D",
        ot_scheme={
            "normPT": True,
            "balanced": True,
            "noZeroPad": False,
            "individualOT": False,
            "2DpTDiff": False,
        },
    ),
    GroundSpaceConfig(
        key="2DpTDiff",
        label=r"$2D_{\Delta p_T}$",
        cost_scheme="2D",
        ot_scheme={
            "normPT": False,
            "balanced": True,
            "noZeroPad": False,
            "individualOT": False,
            "2DpTDiff": True,
        },
    ),
    GroundSpaceConfig(
        key="3D",
        label=r"$3D_{\rm arc}$",
        cost_scheme="3D",
        ot_scheme={
            "normPT": False,
            "balanced": True,
            "noZeroPad": False,
            "individualOT": False,
            "2DpTDiff": False,
        },
    ),
    GroundSpaceConfig(
        key="3D_chord",
        label=r"$3D_{\rm chord}$",
        cost_scheme="3D_chord",
        ot_scheme={
            "normPT": False,
            "balanced": True,
            "noZeroPad": False,
            "individualOT": False,
            "2DpTDiff": False,
        },
        kwargs={"r": 0.5},
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n-pairs",
        type=int,
        default=1000,
        help="Number of measured event pairs. Default: 1000",
    )
    parser.add_argument(
        "--n-warmup",
        type=int,
        default=20,
        help="Number of untimed warmup pairs per ground space. Default: 20",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Random seed used to sample event pairs. Default: 123",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/ADC2021/background_for_training.h5"),
        help="Input HDF5 file. Default: data/ADC2021/background_for_training.h5",
    )
    parser.add_argument(
        "--dataset-key",
        default="Particles",
        help="Dataset key inside the HDF5 file. Default: Particles",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help=f"Output JSON path. Default: {DEFAULT_OUTPUT_JSON}",
    )
    parser.add_argument(
        "--output-tex",
        type=Path,
        default=DEFAULT_OUTPUT_TEX,
        help=f"Output LaTeX table path. Default: {DEFAULT_OUTPUT_TEX}",
    )
    parser.add_argument(
        "--sinkhorn-reg",
        type=float,
        default=0.1,
        help="Entropic regularization used for POT sinkhorn2. Default: 0.1",
    )
    parser.add_argument(
        "--sinkhorn-num-iter",
        type=int,
        default=1000,
        help="Maximum Sinkhorn iterations. Default: 1000",
    )
    parser.add_argument(
        "--sinkhorn-stop-thr",
        type=float,
        default=1e-9,
        help="Sinkhorn stopping threshold. Default: 1e-9",
    )
    parser.add_argument(
        "--sinkhorn-method",
        choices=["sinkhorn", "sinkhorn_log"],
        default="sinkhorn_log",
        help="POT sinkhorn2 backend. Default: sinkhorn_log",
    )
    return parser.parse_args()


def resolve_root_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def sample_pair_indices(n_total: int, n_pairs_total: int, seed: int):
    rng = np.random.default_rng(seed)
    source_indices = rng.integers(0, n_total, size=n_pairs_total)
    target_indices = rng.integers(0, n_total, size=n_pairs_total)

    same_mask = source_indices == target_indices
    target_indices[same_mask] = (target_indices[same_mask] + 1) % n_total

    return source_indices.astype(int), target_indices.astype(int)


def load_events(dataset, indices: np.ndarray) -> np.ndarray:
    events = np.empty((len(indices), dataset.shape[1], 3), dtype=dataset.dtype)
    for output_index, input_index in enumerate(indices):
        events[output_index] = dataset[int(input_index), :, 0:3]
    return events


def load_sampled_pairs(data_path: Path, dataset_key: str, n_pairs_total: int, seed: int):
    if not data_path.exists():
        raise FileNotFoundError(data_path)

    with h5py.File(data_path, "r") as handle:
        if dataset_key not in handle:
            raise KeyError(f"Dataset key '{dataset_key}' not found in {data_path}.")

        dataset = handle[dataset_key]
        if dataset.ndim < 3 or dataset.shape[2] < 3:
            raise ValueError(
                f"Expected dataset with shape (events, particles, >=3), got {dataset.shape}."
            )

        source_indices, target_indices = sample_pair_indices(
            dataset.shape[0], n_pairs_total, seed
        )
        source_events = load_events(dataset, source_indices)
        target_events = load_events(dataset, target_indices)

    return source_events, target_events, source_indices, target_indices


def prepare_ot_problem(
    source_event: np.ndarray,
    target_event: np.ndarray,
    config: GroundSpaceConfig,
):
    """Apply the same preprocessing as centralFunctions.get_w2."""
    xs = source_event
    xt = target_event
    ot_scheme = config.ot_scheme.copy()

    if ot_scheme["noZeroPad"]:
        source_mask = ~np.all(xs == 0.0, axis=1)
        target_mask = ~np.all(xt == 0.0, axis=1)
        xs = xs[source_mask]
        xt = xt[target_mask]

    if ot_scheme["2DpTDiff"]:
        xs[-1, 0] = 0
        xt[-1, 0] = 0
        pT_diff = np.sum(xs[:, 0] - xt[:, 0])
        if pT_diff > 0:
            xt[-1, 0] = pT_diff
        else:
            xs[-1, 0] = -pT_diff

    a, b = cf.getMasses(xs, xt, ot_scheme, config.cost_scheme)

    if ot_scheme["normPT"]:
        total_pT_source = xs[:, 0].sum()
        total_pT_target = xt[:, 0].sum()
        xs[:, 0] = xs[:, 0] / total_pT_source
        xt[:, 0] = xt[:, 0] / total_pT_target

    cost_matrix = cf.calcGroundCostMatrix(
        xs,
        xt,
        config.cost_scheme,
        r=config.kwargs.get("r", None),
    )
    return a, b, cost_matrix


def restrict_to_positive_mass_support(a, b, cost_matrix):
    positive_source = np.asarray(a) > 0
    positive_target = np.asarray(b) > 0
    if not np.any(positive_source) or not np.any(positive_target):
        raise ValueError("Cannot run Sinkhorn with no positive mass support.")

    return (
        np.asarray(a)[positive_source],
        np.asarray(b)[positive_target],
        cost_matrix[np.ix_(positive_source, positive_target)],
    )


def calculate_exact_distance(
    source_event: np.ndarray,
    target_event: np.ndarray,
    config: GroundSpaceConfig,
):
    value = cf.get_w2(
        source_event,
        target_event,
        config.cost_scheme,
        config.ot_scheme.copy(),
        kwargs=dict(config.kwargs),
    )
    return value, None


def extract_sinkhorn_diagnostics(log, sinkhorn_num_iter: int, sinkhorn_stop_thr: float):
    err_values = [float(value) for value in log.get("err", [])]
    final_error = err_values[-1] if err_values else None
    niter = int(log.get("niter", -1))

    # POT iterates from 0, so niter == numItermax - 1 indicates the cap was reached.
    reached_iteration_limit = niter >= sinkhorn_num_iter - 1
    below_stop_threshold = (
        final_error is not None and math.isfinite(final_error) and final_error <= sinkhorn_stop_thr
    )

    return {
        "niter": niter,
        "final_error": final_error,
        "n_logged_errors": len(err_values),
        "reached_iteration_limit": reached_iteration_limit,
        "below_stop_threshold": below_stop_threshold,
        "converged_before_limit": below_stop_threshold and not reached_iteration_limit,
    }


def calculate_sinkhorn_distance(
    source_event: np.ndarray,
    target_event: np.ndarray,
    config: GroundSpaceConfig,
    sinkhorn_reg: float,
    sinkhorn_num_iter: int,
    sinkhorn_stop_thr: float,
    sinkhorn_method: str,
):
    if not config.ot_scheme["balanced"]:
        raise ValueError("Sinkhorn benchmark is configured for balanced OT only.")

    a, b, cost_matrix = prepare_ot_problem(source_event, target_event, config)
    a, b, cost_matrix = restrict_to_positive_mass_support(a, b, cost_matrix)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        value, log = ot.sinkhorn2(
            a,
            b,
            cost_matrix,
            reg=sinkhorn_reg,
            method=sinkhorn_method,
            numItermax=sinkhorn_num_iter,
            stopThr=sinkhorn_stop_thr,
            log=True,
            warn=False,
        )
    diagnostics = extract_sinkhorn_diagnostics(
        log,
        sinkhorn_num_iter=sinkhorn_num_iter,
        sinkhorn_stop_thr=sinkhorn_stop_thr,
    )
    return value, diagnostics


def calculate_distance(
    method_key: str,
    source_event: np.ndarray,
    target_event: np.ndarray,
    config: GroundSpaceConfig,
    args: argparse.Namespace,
):
    if method_key == "exact_emd":
        return calculate_exact_distance(source_event, target_event, config)
    if method_key == "sinkhorn":
        return calculate_sinkhorn_distance(
            source_event,
            target_event,
            config,
            sinkhorn_reg=args.sinkhorn_reg,
            sinkhorn_num_iter=args.sinkhorn_num_iter,
            sinkhorn_stop_thr=args.sinkhorn_stop_thr,
            sinkhorn_method=args.sinkhorn_method,
        )
    raise ValueError(f"Unsupported timing method '{method_key}'.")


def run_warmup(
    source_events: np.ndarray,
    target_events: np.ndarray,
    config: GroundSpaceConfig,
    method_key: str,
    n_warmup: int,
    args: argparse.Namespace,
) -> None:
    for pair_index in range(n_warmup):
        source_event = source_events[pair_index].copy()
        target_event = target_events[pair_index].copy()
        calculate_distance(
            method_key,
            source_event,
            target_event,
            config,
            args,
        )


def time_ground_space(
    source_events: np.ndarray,
    target_events: np.ndarray,
    config: GroundSpaceConfig,
    method_key: str,
    n_warmup: int,
    args: argparse.Namespace,
) -> tuple[list[float], list[dict]]:
    times_ms = []
    diagnostics = []
    measured_start = n_warmup

    for pair_index in range(measured_start, len(source_events)):
        source_event = source_events[pair_index].copy()
        target_event = target_events[pair_index].copy()

        start_ns = time.perf_counter_ns()
        _, diagnostic = calculate_distance(
            method_key,
            source_event,
            target_event,
            config,
            args,
        )
        elapsed_ns = time.perf_counter_ns() - start_ns
        times_ms.append(elapsed_ns / 1_000_000.0)
        if diagnostic is not None:
            diagnostics.append(diagnostic)

    return times_ms, diagnostics


def summarize_times(times_ms: list[float]) -> dict[str, float]:
    values = np.asarray(times_ms, dtype=np.float64)
    if values.size == 0:
        raise ValueError("Cannot summarize an empty timing array.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Timing array contains non-finite values.")

    return {
        "mean_ms": float(np.mean(values)),
        "std_ms": float(np.std(values)),
        "median_ms": float(np.median(values)),
        "min_ms": float(np.min(values)),
        "max_ms": float(np.max(values)),
    }


def summarize_sinkhorn_diagnostics(diagnostics: list[dict]) -> dict[str, float | int | None]:
    if not diagnostics:
        return {}

    niter_values = np.asarray([entry["niter"] for entry in diagnostics], dtype=np.int64)
    final_errors = [
        entry["final_error"]
        for entry in diagnostics
        if entry["final_error"] is not None and math.isfinite(entry["final_error"])
    ]
    reached_iteration_limit = [
        entry["reached_iteration_limit"] for entry in diagnostics
    ]
    below_stop_threshold = [entry["below_stop_threshold"] for entry in diagnostics]
    converged_before_limit = [
        entry["converged_before_limit"] for entry in diagnostics
    ]

    summary = {
        "n_calls": len(diagnostics),
        "n_converged_before_limit": int(sum(converged_before_limit)),
        "converged_fraction": float(sum(converged_before_limit) / len(diagnostics)),
        "n_reached_iteration_limit": int(sum(reached_iteration_limit)),
        "reached_iteration_limit_fraction": float(
            sum(reached_iteration_limit) / len(diagnostics)
        ),
        "n_below_stop_threshold": int(sum(below_stop_threshold)),
        "below_stop_threshold_fraction": float(
            sum(below_stop_threshold) / len(diagnostics)
        ),
        "mean_niter": float(np.mean(niter_values)),
        "median_niter": float(np.median(niter_values)),
        "max_niter": int(np.max(niter_values)),
        "min_niter": int(np.min(niter_values)),
    }

    if final_errors:
        error_values = np.asarray(final_errors, dtype=np.float64)
        summary.update(
            {
                "mean_final_error": float(np.mean(error_values)),
                "median_final_error": float(np.median(error_values)),
                "max_final_error": float(np.max(error_values)),
                "min_final_error": float(np.min(error_values)),
            }
        )
    else:
        summary.update(
            {
                "mean_final_error": None,
                "median_final_error": None,
                "max_final_error": None,
                "min_final_error": None,
            }
        )

    return summary


def format_sigfig(value: float, sig_figs: int = 3) -> str:
    if not math.isfinite(value):
        raise ValueError(f"Cannot format non-finite value: {value}")
    if value == 0:
        return "0"

    exponent = math.floor(math.log10(abs(value)))
    decimals = sig_figs - exponent - 1
    if decimals > 0:
        return f"{value:.{decimals}f}"

    return f"{round(value, -decimals):.0f}"


def render_timing_table(
    results: dict,
    n_pairs: int,
    n_warmup: int,
    sinkhorn_reg: float,
    sinkhorn_num_iter: int,
    sinkhorn_method: str,
) -> str:
    measured_pair_word = "pair" if n_pairs == 1 else "pairs"
    warmup_pair_word = "pair" if n_warmup == 1 else "pairs"
    lines = [
        "% Auto-generated by experiments/OT/benchmark_ot_timing.py",
        r"\begin{table}[ht]",
        r"    \centering",
        r"    \begin{tabular}{c|c|c|c|c}",
        (
            r"    Ground space & Exact EMD [ms] & Sinkhorn [ms] & "
            r"Sinkhorn / exact & Sinkhorn conv. \\"
        ),
        r"    \hline",
    ]

    for config in GROUND_SPACE_CONFIGS:
        exact_summary = results[config.key]["methods"]["exact_emd"]["summary"]
        sinkhorn_summary = results[config.key]["methods"]["sinkhorn"]["summary"]
        exact_mean = exact_summary["mean_ms"]
        sinkhorn_mean = sinkhorn_summary["mean_ms"]
        exact_cell = (
            rf"{format_sigfig(exact_mean)} $\pm$ "
            rf"{format_sigfig(exact_summary['std_ms'])}"
        )
        sinkhorn_cell = (
            rf"{format_sigfig(sinkhorn_mean)} $\pm$ "
            rf"{format_sigfig(sinkhorn_summary['std_ms'])}"
        )
        ratio = sinkhorn_mean / exact_mean
        convergence = sinkhorn_summary.get("convergence", {})
        converged = convergence.get("n_converged_before_limit", 0)
        total = convergence.get("n_calls", n_pairs)
        lines.append(
            rf"    {config.label} & {exact_cell} & {sinkhorn_cell} & "
            rf"{format_sigfig(ratio)} & {converged}/{total} \\"
        )

    lines.extend(
        [
            r"    \end{tabular}",
            r"    \caption{",
            (
                rf"    Average single-pair OT computation time for background-background "
                rf"event pairs. Each entry reports the mean and standard deviation over "
                rf"{n_pairs} measured {measured_pair_word} after {n_warmup} untimed "
                rf"warmup {warmup_pair_word}. "
                r"Only the call to the OT distance calculation is timed. "
                rf"Sinkhorn timings use entropic regularization "
                rf"$\epsilon={sinkhorn_reg:g}$, the POT ``{sinkhorn_method}'' "
                rf"backend, and at most {sinkhorn_num_iter} iterations. "
                r"``Sinkhorn conv.'' counts calls whose logged final error is below "
                r"the stopping threshold before the iteration cap is reached."
            ),
            r"    }",
            r"    \label{tab:ot_timing}",
            r"\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def package_versions() -> dict[str, str]:
    versions = {
        "python": sys.version.replace("\n", " "),
        "numpy": np.__version__,
        "h5py": h5py.__version__,
    }

    try:
        import ot

        versions["POT"] = getattr(ot, "__version__", "unknown")
    except Exception as exc:  # pragma: no cover - metadata only
        versions["POT"] = f"unavailable: {exc}"

    return versions


def make_metadata(
    args: argparse.Namespace,
    data_path: Path,
    source_indices: np.ndarray,
    target_indices: np.ndarray,
    event_dtype: np.dtype,
) -> dict:
    n_warmup = args.n_warmup
    return {
        "n_pairs": args.n_pairs,
        "n_warmup": args.n_warmup,
        "seed": args.seed,
        "data_path": str(data_path.relative_to(ROOT) if data_path.is_relative_to(ROOT) else data_path),
        "dataset_key": args.dataset_key,
        "timed_region": (
            "exact_emd: centralFunctions.get_w2; sinkhorn: same preprocessing "
            "with ot.sinkhorn2 solver"
        ),
        "pair_type": "background-background",
        "event_dtype": str(event_dtype),
        "methods": {
            "exact_emd": {
                "description": "Exact balanced OT using POT emd2 via centralFunctions.get_w2.",
            },
            "sinkhorn": {
                "description": "Entropic balanced OT using POT sinkhorn2.",
                "reg": args.sinkhorn_reg,
                "method": args.sinkhorn_method,
                "numItermax": args.sinkhorn_num_iter,
                "stopThr": args.sinkhorn_stop_thr,
                "zero_mass_handling": "Rows/columns with zero mass are removed before Sinkhorn.",
            },
        },
        "platform": platform.platform(),
        "processor": platform.processor(),
        "versions": package_versions(),
        "warmup_pair_indices": [
            [int(source), int(target)]
            for source, target in zip(source_indices[:n_warmup], target_indices[:n_warmup])
        ],
        "measured_pair_indices": [
            [int(source), int(target)]
            for source, target in zip(source_indices[n_warmup:], target_indices[n_warmup:])
        ],
    }


def run_benchmark(args: argparse.Namespace) -> tuple[dict, str]:
    data_path = resolve_root_path(args.data_path)
    n_pairs_total = args.n_warmup + args.n_pairs
    source_events, target_events, source_indices, target_indices = load_sampled_pairs(
        data_path,
        args.dataset_key,
        n_pairs_total,
        args.seed,
    )

    ground_space_results = {}
    for config in GROUND_SPACE_CONFIGS:
        print(f"Timing {config.key}...")
        method_results = {}
        for method_key in ["exact_emd", "sinkhorn"]:
            print(f"  {method_key}...")
            run_warmup(
                source_events,
                target_events,
                config,
                method_key,
                args.n_warmup,
                args,
            )
            times_ms, diagnostics = time_ground_space(
                source_events,
                target_events,
                config,
                method_key,
                args.n_warmup,
                args,
            )
            summary = summarize_times(times_ms)
            if diagnostics:
                summary["convergence"] = summarize_sinkhorn_diagnostics(diagnostics)

            method_results[method_key] = {
                "times_ms": times_ms,
                "diagnostics": diagnostics,
                "summary": summary,
            }

        ground_space_results[config.key] = {
            "label": config.label,
            "cost_scheme": config.cost_scheme,
            "ot_scheme": config.ot_scheme,
            "kwargs": config.kwargs,
            "methods": method_results,
        }

    results = {
        "metadata": make_metadata(
            args,
            data_path,
            source_indices,
            target_indices,
            source_events.dtype,
        ),
        "ground_spaces": ground_space_results,
    }
    table_text = render_timing_table(
        ground_space_results,
        n_pairs=args.n_pairs,
        n_warmup=args.n_warmup,
        sinkhorn_reg=args.sinkhorn_reg,
        sinkhorn_num_iter=args.sinkhorn_num_iter,
        sinkhorn_method=args.sinkhorn_method,
    )

    return results, table_text


def validate_args(args: argparse.Namespace) -> None:
    if args.n_pairs <= 0:
        raise ValueError("--n-pairs must be positive.")
    if args.n_warmup < 0:
        raise ValueError("--n-warmup must be non-negative.")
    if args.sinkhorn_reg <= 0:
        raise ValueError("--sinkhorn-reg must be positive.")
    if args.sinkhorn_num_iter <= 0:
        raise ValueError("--sinkhorn-num-iter must be positive.")
    if args.sinkhorn_stop_thr <= 0:
        raise ValueError("--sinkhorn-stop-thr must be positive.")


def print_summary(results: dict) -> None:
    print("\nOT timing summary [ms per event pair]")
    print("-------------------------------------")
    for config in GROUND_SPACE_CONFIGS:
        exact_summary = results["ground_spaces"][config.key]["methods"]["exact_emd"][
            "summary"
        ]
        sinkhorn_summary = results["ground_spaces"][config.key]["methods"]["sinkhorn"][
            "summary"
        ]
        exact_mean = exact_summary["mean_ms"]
        sinkhorn_mean = sinkhorn_summary["mean_ms"]
        ratio = sinkhorn_mean / exact_mean
        convergence = sinkhorn_summary.get("convergence", {})
        converged = convergence.get("n_converged_before_limit", 0)
        total = convergence.get("n_calls", 0)
        print(
            f"{config.key:10s}: "
            f"exact {format_sigfig(exact_mean)} +/- "
            f"{format_sigfig(exact_summary['std_ms'])}; "
            f"sinkhorn {format_sigfig(sinkhorn_mean)} +/- "
            f"{format_sigfig(sinkhorn_summary['std_ms'])}; "
            f"ratio {format_sigfig(ratio)}; "
            f"converged {converged}/{total}"
        )


def main() -> None:
    args = parse_args()
    validate_args(args)

    output_json = resolve_root_path(args.output_json)
    output_tex = resolve_root_path(args.output_tex)

    results, table_text = run_benchmark(args)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_tex.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, indent=2))
    output_tex.write_text(table_text)

    print_summary(results)
    print(f"\nWrote {output_json}")
    print(f"Wrote {output_tex}")


if __name__ == "__main__":
    main()
