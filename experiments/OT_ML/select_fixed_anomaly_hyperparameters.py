#!/usr/bin/env python3
"""
Select one anomaly-kNN k and one one-class-SVM gamma per ground space and N.

Selection uses only the stored training distance matrices. Validation AUC is
computed independently on each of the five disjoint training splits and then
averaged across splits. The single maximizer is subsequently fixed for all
signals and all test repeats at that ground-space/N combination.

Usage:
  python experiments/OT_ML/select_fixed_anomaly_hyperparameters.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "functions"))
import centralFunctions as cf


GROUND_SPACES = ["3D", "3D_chord"]
N_EVENTS_LIST = [100, 500, 1000, 2000]
N_EVENTS_PER_BLOCK = 10000
N_INDEPENDENT_SPLITS = 5
SIG_ALIAS_LIST = ["sig_A", "sig_h0", "sig_hch", "sig_LQ"]
RANDOM_SEED = 100
VAL_FRACTION = 0.2
NU = 0.2
GAMMA_LIST = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55]
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "fixed_anomaly_hyperparameters.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ground-spaces",
        nargs="+",
        choices=GROUND_SPACES,
        default=GROUND_SPACES,
        help="Ground spaces to tune. Default: 3D and 3D_chord.",
    )
    parser.add_argument(
        "--n-events",
        nargs="+",
        type=int,
        choices=N_EVENTS_LIST,
        default=N_EVENTS_LIST,
        help="Event counts to tune. Default: all configured values.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Selection JSON path. Default: {DEFAULT_OUTPUT}",
    )
    return parser.parse_args()


def load_block(ground_space: str, name1: str, name2: str, split: str):
    path = (
        ROOT
        / "data"
        / "dist_mat"
        / ground_space
        / f"{name1}_{name2}_{ground_space}_{split}.npy"
    )
    return np.load(path, mmap_mode="r")


def class_indices(stat_n: int, repeat: int) -> np.ndarray:
    split_stride = N_EVENTS_PER_BLOCK // N_INDEPENDENT_SPLITS
    start = repeat * split_stride
    return np.arange(start, start + stat_n)


def split_train_and_val(indices: np.ndarray, stat_n: int, repeat: int):
    val_size = max(1, int(indices.size * VAL_FRACTION))
    val_size = min(val_size, indices.size - 2)
    rng = np.random.default_rng(RANDOM_SEED + stat_n * 10 + repeat)
    shuffled = rng.permutation(indices)
    return shuffled[:-val_size], shuffled[-val_size:]


def select_knn(ground_space: str, stat_n: int):
    blocks = {
        "bb": load_block(ground_space, "bkg", "bkg", "train"),
        "ba": load_block(ground_space, "bkg", "aug_bkg", "train"),
        "ab": load_block(ground_space, "aug_bkg", "bkg", "train"),
        "aa": load_block(ground_space, "aug_bkg", "aug_bkg", "train"),
    }
    k_values = list(range(3, int((2 * stat_n) ** 0.5), 2))
    validation_auc = np.empty((N_INDEPENDENT_SPLITS, len(k_values)))
    labels = np.array([0] * stat_n + [1] * stat_n)

    for repeat in range(N_INDEPENDENT_SPLITS):
        sample = class_indices(stat_n, repeat)
        train_matrix = np.block(
            [
                [
                    blocks["bb"][np.ix_(sample, sample)],
                    blocks["ba"][np.ix_(sample, sample)],
                ],
                [
                    blocks["ab"][np.ix_(sample, sample)],
                    blocks["aa"][np.ix_(sample, sample)],
                ],
            ]
        )

        val_size = int(labels.size * VAL_FRACTION)
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=val_size,
            random_state=RANDOM_SEED,
        )
        fit_idx, val_idx = next(splitter.split(np.zeros(labels.size), labels))
        fit_matrix = train_matrix[np.ix_(fit_idx, fit_idx)]
        val_matrix = train_matrix[np.ix_(val_idx, fit_idx)]
        fit_labels = labels[fit_idx]
        val_labels = labels[val_idx]

        for candidate_index, k_value in enumerate(k_values):
            model = KNeighborsClassifier(
                n_neighbors=k_value,
                metric="precomputed",
            )
            model.fit(fit_matrix, fit_labels)
            prediction = model.predict_proba(val_matrix)[:, 1]
            validation_auc[repeat, candidate_index] = roc_auc_score(
                val_labels, prediction
            )

    mean_auc = validation_auc.mean(axis=0)
    std_auc = validation_auc.std(axis=0)
    selected_index = int(np.argmax(mean_auc))
    return {
        "k": k_values[selected_index],
        "validation_auc_mean": float(mean_auc[selected_index]),
        "validation_auc_std": float(std_auc[selected_index]),
        "candidate_k": k_values,
        "candidate_validation_auc_mean": mean_auc.tolist(),
        "candidate_validation_auc_std": std_auc.tolist(),
    }


def select_one_class_svm(ground_space: str, stat_n: int):
    bkg_train = load_block(ground_space, "bkg", "bkg", "train")
    sig_train = {
        alias: load_block(ground_space, alias, "bkg", "train")
        for alias in SIG_ALIAS_LIST
    }
    validation_auc = np.empty((N_INDEPENDENT_SPLITS, len(GAMMA_LIST)))

    for repeat in range(N_INDEPENDENT_SPLITS):
        sample = class_indices(stat_n, repeat)
        fit_idx, val_idx = split_train_and_val(sample, stat_n, repeat)
        train_matrix = bkg_train[np.ix_(fit_idx, fit_idx)]
        bkg_val = bkg_train[np.ix_(val_idx, fit_idx)]
        sig_val = [
            sig_train[alias][np.ix_(val_idx, fit_idx)]
            for alias in SIG_ALIAS_LIST
        ]
        val_matrix = np.vstack([bkg_val] + sig_val)
        val_labels = np.array(
            [1] * len(val_idx) + [-1] * (len(val_idx) * len(SIG_ALIAS_LIST))
        )

        for candidate_index, gamma in enumerate(GAMMA_LIST):
            auc, _, _ = cf.OneClassSVM_with_distance_matrix(
                train_matrix,
                val_matrix,
                val_labels,
                gamma,
                NU,
            )
            validation_auc[repeat, candidate_index] = auc

    mean_auc = validation_auc.mean(axis=0)
    std_auc = validation_auc.std(axis=0)
    selected_index = int(np.argmax(mean_auc))
    return {
        "nu": NU,
        "gamma": GAMMA_LIST[selected_index],
        "validation_auc_mean": float(mean_auc[selected_index]),
        "validation_auc_std": float(std_auc[selected_index]),
        "candidate_gamma": GAMMA_LIST,
        "candidate_validation_auc_mean": mean_auc.tolist(),
        "candidate_validation_auc_std": std_auc.tolist(),
    }


def main() -> None:
    args = parse_args()
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    output = {
        "schema_version": 1,
        "selection_policy": {
            "description": (
                "One hyperparameter per ground space and N, selected by maximum "
                "mean training-only validation AUC across five disjoint splits."
            ),
            "n_independent_splits": N_INDEPENDENT_SPLITS,
            "validation_fraction": VAL_FRACTION,
            "random_seed": RANDOM_SEED,
            "anomaly_knn_validation": "background versus anomaly-augmented background",
            "one_class_svm_validation": (
                "background versus the four signal training samples combined"
            ),
        },
        "ground_spaces": {},
    }

    for ground_space in args.ground_spaces:
        output["ground_spaces"][ground_space] = {}
        for stat_n in args.n_events:
            print(f"Selecting fixed hyperparameters: {ground_space}, N={stat_n}")
            knn_result = select_knn(ground_space, stat_n)
            svm_result = select_one_class_svm(ground_space, stat_n)
            output["ground_spaces"][ground_space][str(stat_n)] = {
                "anomaly_knn": knn_result,
                "one_class_svm": svm_result,
            }
            print(
                f"  k={knn_result['k']} "
                f"(validation AUC={knn_result['validation_auc_mean']:.4f}); "
                f"nu={svm_result['nu']}, gamma={svm_result['gamma']} "
                f"(validation AUC={svm_result['validation_auc_mean']:.4f})"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        json.dump(output, handle, indent=2)
        handle.write("\n")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
