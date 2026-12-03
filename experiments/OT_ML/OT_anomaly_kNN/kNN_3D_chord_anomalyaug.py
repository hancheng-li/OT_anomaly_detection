"""
kNN anomaly detection using precomputed OT distance matrices.
Trains on bkg + anomaly-augmented bkg; tests on bkg + real signals.
Ground space: 3D_chord

Uses one predetermined k per N for every independent repeat.

Usage:  python kNN_3D_chord_anomalyaug.py --n-events 100 500 1000 2000
Outputs (in results/JSON_Files/): kNN_3D_chord_anomalyaug_N100.json, ..., kNN_3D_chord_anomalyaug_N2000.json
"""

import argparse
import os
import sys

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_PATH = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
OT_ML_PATH = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, os.path.join(BASE_PATH, "functions"))
sys.path.insert(0, OT_ML_PATH)
import centralFunctions as cf
from fixed_anomaly_config import fixed_knn_by_n

# ====================== CONFIGURABLE PARAMETERS ======================
GROUND_SPACE = "3D_chord"
N_EVENTS_PER_BLOCK = 10000
STATISTICS_LIST = [100, 500, 1000, 2000]
N_INDEPENDENT_SPLITS = 5
K_NEIGHBORS_BY_N = fixed_knn_by_n(GROUND_SPACE)

DIST_MAT_DIR = os.path.join(BASE_PATH, "data", "dist_mat", GROUND_SPACE)
OUTPUT_DIR = os.path.join(BASE_PATH, "results", "JSON_Files")
OUTPUT_JSON = "kNN_3D_chord_anomalyaug.json"
SIG_ALIAS_LIST = ["sig_A", "sig_h0", "sig_hch", "sig_LQ"]
# ======================================================================


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n-events",
        type=int,
        nargs="+",
        choices=STATISTICS_LIST,
        default=STATISTICS_LIST,
        help="Event-count result sets to generate. Default: all configured values.",
    )
    return parser.parse_args()


def load_block(name1, name2, split):
    path = os.path.join(DIST_MAT_DIR, f"{name1}_{name2}_{GROUND_SPACE}_{split}.npy")
    return np.load(path)


def assemble_train_matrix():
    """Build (2n x 2n) training matrix from bkg + aug_bkg blocks."""
    n = N_EVENTS_PER_BLOCK
    matrix = np.empty((2 * n, 2 * n), dtype=np.float32)
    matrix[:n, :n] = load_block("bkg", "bkg", "train")
    matrix[:n, n:] = load_block("bkg", "aug_bkg", "train")
    matrix[n:, :n] = load_block("aug_bkg", "bkg", "train")
    matrix[n:, n:] = load_block("aug_bkg", "aug_bkg", "train")
    return matrix


def assemble_test_matrix(alias):
    """Build test matrix (n_test, n_train) for a given signal type.

    Raw _test blocks are (n_train, n_test). The assembled matrix is transposed
    to yield (test_events x train_events).
    """
    n = N_EVENTS_PER_BLOCK
    raw = np.empty((2 * n, 2 * n), dtype=np.float32)
    raw[:n, :n] = load_block("bkg", "bkg", "test")
    raw[:n, n:] = load_block("bkg", alias, "test")
    raw[n:, :n] = load_block("aug_bkg", "bkg", "test")
    raw[n:, n:] = load_block("aug_bkg", alias, "test")
    return raw.T


def output_path_for_statistics(stat_n):
    base, ext = os.path.splitext(OUTPUT_JSON)
    return os.path.join(OUTPUT_DIR, f"{base}_N{stat_n}{ext}")


def get_independent_indices(stat_n):
    """Return 5 disjoint index arrays, each with stat_n class-0 + stat_n class-1."""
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
        class0_idx = np.arange(start, end)
        class1_idx = np.arange(n + start, n + end)
        indices.append(np.concatenate([class0_idx, class1_idx]))
    return indices


def evaluate_independent_sets(
    train_matrix,
    test_matrix,
    train_labels_base,
    test_labels_base,
    stat_n,
    k_neighbors,
):
    """Evaluate predetermined-k kNN on five paired, disjoint train/test sets."""
    split_indices = get_independent_indices(stat_n)
    metric_dict = {}
    aucs = np.zeros(N_INDEPENDENT_SPLITS)

    for i, idx in enumerate(split_indices):
        train_sub = train_matrix[np.ix_(idx, idx)]
        train_labels = train_labels_base[idx]

        # rows index test events, columns index train events
        test_sub = test_matrix[np.ix_(idx, idx)]
        test_labels = test_labels_base[idx]

        knn = KNeighborsClassifier(n_neighbors=k_neighbors, metric="precomputed")
        knn.fit(train_sub, train_labels)
        pred = knn.predict_proba(test_sub)[:, 1]

        kNN_metrics = cf.kNN_ROC_metrics(
            test_labels, prediction_proba=pred, Interpolate=True
        )
        metric_dict[f"repeat{i}"] = kNN_metrics
        aucs[i] = kNN_metrics[0]

    return metric_dict, float(np.mean(aucs)), float(np.std(aucs))


def main(statistics_list=None):
    statistics_list = STATISTICS_LIST if statistics_list is None else statistics_list
    n = N_EVENTS_PER_BLOCK
    train_labels_base = np.array([0] * n + [1] * n)  # bkg vs aug_bkg
    test_labels_base = np.array([0] * n + [1] * n)  # bkg vs real sig

    print("Loading training blocks (bkg + aug_bkg)...")
    train_matrix = assemble_train_matrix()
    print(f"  shape: {train_matrix.shape}")

    score_dict_by_n = {stat_n: {} for stat_n in statistics_list}
    summary_by_n = {stat_n: {"avg": [], "std": []} for stat_n in statistics_list}

    for alias in SIG_ALIAS_LIST:
        print(f"\n{'=' * 60}")
        print(f"Testing against {alias} | ground space: {GROUND_SPACE}")
        print("=" * 60)

        test_matrix = assemble_test_matrix(alias)
        print(f"  test matrix shape: {test_matrix.shape}")

        for stat_n in statistics_list:
            k_neighbors = K_NEIGHBORS_BY_N[stat_n]
            print(f"\nEvaluating N={stat_n} with {N_INDEPENDENT_SPLITS} independent sets...")
            metric_dict, avg_auc, std_auc = evaluate_independent_sets(
                train_matrix,
                test_matrix,
                train_labels_base,
                test_labels_base,
                stat_n,
                k_neighbors,
            )
            print(f"AUC = {avg_auc:.4f} +/- {std_auc:.4f} | fixed k={k_neighbors}")

            score_dict_by_n[stat_n][alias] = metric_dict
            summary_by_n[stat_n]["avg"].append(avg_auc)
            summary_by_n[stat_n]["std"].append(std_auc)

    for stat_n in statistics_list:
        print(f"\n{'=' * 60}")
        print(f"Summary for N={stat_n}")
        print("=" * 60)
        for i, alias in enumerate(SIG_ALIAS_LIST):
            print(
                f"  {alias}: AUC = {summary_by_n[stat_n]['avg'][i]:.4f} +/- "
                f"{summary_by_n[stat_n]['std'][i]:.4f}"
            )

        converted = cf.transpose_and_convert_dict(score_dict_by_n[stat_n])
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        out_path = output_path_for_statistics(stat_n)
        cf.dump_json(converted, out_path)
        print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main(parse_args().n_events)
