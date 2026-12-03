"""
kNN classification using precomputed OT distance matrices.
Ground space: 2D with pT difference

Usage:  python kNN_distance_matrix_2DpTDiff.py
Outputs (in results/JSON_Files/): kNN_distance_matrix_2DpTDiff_N100.json, ..., kNN_distance_matrix_2DpTDiff_N2000.json
"""

import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_PATH = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
sys.path.insert(0, os.path.join(BASE_PATH, "functions"))
import centralFunctions as cf

# ====================== CONFIGURABLE PARAMETERS ======================
GROUND_SPACE = "2DpTDiff"
N_EVENTS_PER_BLOCK = 10000
VAL_FRACTION = 0.2
STATISTICS_LIST = [100, 500, 1000, 2000]
N_INDEPENDENT_SPLITS = 5

DIST_MAT_DIR = os.path.join(BASE_PATH, "data", "dist_mat", GROUND_SPACE)
OUTPUT_DIR = os.path.join(BASE_PATH, "results", "JSON_Files")
OUTPUT_JSON = "kNN_distance_matrix_2DpTDiff.json"
SIG_ALIAS_LIST = ["sig_A", "sig_h0", "sig_hch", "sig_LQ"]
# ======================================================================


def load_block(name1, name2, split):
    path = os.path.join(DIST_MAT_DIR, f"{name1}_{name2}_{GROUND_SPACE}_{split}.npy")
    return np.load(path)


def assemble_train_matrix(alias):
    """Build (2n x 2n) training distance matrix from 4 precomputed blocks."""
    n = N_EVENTS_PER_BLOCK
    matrix = np.empty((2 * n, 2 * n), dtype=np.float32)
    matrix[:n, :n] = load_block("bkg", "bkg", "train")
    matrix[:n, n:] = load_block("bkg", alias, "train")
    matrix[n:, :n] = load_block(alias, "bkg", "train")
    matrix[n:, n:] = load_block(alias, alias, "train")
    return matrix


def assemble_test_matrix(alias):
    """Build test matrix with shape (n_test, n_train).

    Saved _test blocks are (n_train, n_test), so we transpose after assembly.
    """
    n = N_EVENTS_PER_BLOCK
    raw = np.empty((2 * n, 2 * n), dtype=np.float32)
    raw[:n, :n] = load_block("bkg", "bkg", "test")
    raw[:n, n:] = load_block("bkg", alias, "test")
    raw[n:, :n] = load_block(alias, "bkg", "test")
    raw[n:, n:] = load_block(alias, alias, "test")
    return raw.T


def output_path_for_statistics(stat_n):
    base, ext = os.path.splitext(OUTPUT_JSON)
    return os.path.join(OUTPUT_DIR, f"{base}_N{stat_n}{ext}")


def knn_quick_search(train_matrix, train_labels, neighbor_list, val_fraction=0.2):
    """Find best k with a single holdout split."""
    n_total = len(train_labels)
    val_size = int(n_total * val_fraction)
    if val_size <= 0 or val_size >= n_total:
        raise ValueError(
            f"Invalid validation size {val_size} for n_total={n_total}."
        )

    # Keep both classes in fit/validation to avoid undefined ROC AUC.
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=0)
    fit_idx, val_idx = next(splitter.split(np.zeros(n_total), train_labels))

    fit_matrix = train_matrix[np.ix_(fit_idx, fit_idx)]
    val_matrix = train_matrix[np.ix_(val_idx, fit_idx)]
    fit_labels = train_labels[fit_idx]
    val_labels = train_labels[val_idx]

    best_k, best_auc = neighbor_list[0], -1.0
    for k in tqdm(neighbor_list, desc="Searching best k", leave=False):
        knn = KNeighborsClassifier(n_neighbors=k, metric="precomputed")
        knn.fit(fit_matrix, fit_labels)
        pred = knn.predict_proba(val_matrix)[:, 1]
        auc = roc_auc_score(val_labels, pred)
        if auc > best_auc:
            best_auc = auc
            best_k = k
    return best_k


def get_independent_indices(stat_n):
    """Return 5 disjoint index arrays, each with stat_n bkg + stat_n sig events."""
    split_stride = N_EVENTS_PER_BLOCK // N_INDEPENDENT_SPLITS
    if stat_n > split_stride:
        raise ValueError(
            f"stat_n={stat_n} exceeds split stride={split_stride}; sets would overlap"
        )

    indices = []
    n = N_EVENTS_PER_BLOCK
    for split_id in range(N_INDEPENDENT_SPLITS):
        start = split_id * split_stride
        end = start + stat_n
        bkg_idx = np.arange(start, end)
        sig_idx = np.arange(n + start, n + end)
        indices.append(np.concatenate([bkg_idx, sig_idx]))
    return indices


def evaluate_independent_sets(train_matrix, test_matrix, base_labels, stat_n):
    """Train/test on 5 paired disjoint sets and return old-style repeat metrics."""
    split_indices = get_independent_indices(stat_n)
    metric_dict = {}
    aucs = np.zeros(N_INDEPENDENT_SPLITS)
    best_k_list = []

    neighbor_list = list(range(3, int((2 * stat_n) ** 0.5), 2))
    if not neighbor_list:
        raise ValueError(f"No valid k values generated for stat_n={stat_n}")

    for i, idx in enumerate(split_indices):
        train_sub = train_matrix[np.ix_(idx, idx)]
        train_labels_sub = base_labels[idx]
        test_sub = test_matrix[np.ix_(idx, idx)]
        test_labels_sub = base_labels[idx]

        best_k = knn_quick_search(train_sub, train_labels_sub, neighbor_list, VAL_FRACTION)
        best_k_list.append(best_k)

        knn = KNeighborsClassifier(n_neighbors=best_k, metric="precomputed")
        knn.fit(train_sub, train_labels_sub)
        pred = knn.predict_proba(test_sub)[:, 1]

        kNN_metrics = cf.kNN_ROC_metrics(
            test_labels_sub, prediction_proba=pred, Interpolate=True
        )
        metric_dict[f"repeat{i}"] = kNN_metrics
        aucs[i] = kNN_metrics[0]

    return metric_dict, float(np.mean(aucs)), float(np.std(aucs)), best_k_list


def main():
    n = N_EVENTS_PER_BLOCK
    base_labels = np.array([0] * n + [1] * n)

    for stat_n in STATISTICS_LIST:
        print(f"\n{'=' * 60}")
        print(f"Evaluating statistics size N={stat_n}")
        print("=" * 60)

        score_dict = {}
        avg_aucs, std_aucs = [], []

        for alias in SIG_ALIAS_LIST:
            print(f"\n{'-' * 60}")
            print(f"Processing {alias} | ground space: {GROUND_SPACE} | N={stat_n}")
            print("-" * 60)

            print("Loading training blocks...")
            train_matrix = assemble_train_matrix(alias)
            print(f"  shape: {train_matrix.shape}")

            print("Loading test blocks...")
            test_matrix = assemble_test_matrix(alias)
            print(f"  shape: {test_matrix.shape}")

            metric_dict, avg_auc, std_auc, best_k_list = evaluate_independent_sets(
                train_matrix, test_matrix, base_labels, stat_n
            )
            print(f"AUC = {avg_auc:.4f} +/- {std_auc:.4f} | best k per split: {best_k_list}")

            score_dict[alias] = metric_dict
            avg_aucs.append(avg_auc)
            std_aucs.append(std_auc)

        print(f"\n{'=' * 60}")
        print(f"Summary for N={stat_n}")
        print("=" * 60)
        for i, alias in enumerate(SIG_ALIAS_LIST):
            print(f"  {alias}: AUC = {avg_aucs[i]:.4f} +/- {std_aucs[i]:.4f}")

        converted = cf.transpose_and_convert_dict(score_dict)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        out_path = output_path_for_statistics(stat_n)
        cf.dump_json(converted, out_path)
        print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
