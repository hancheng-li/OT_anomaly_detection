"""
kNN anomaly detection using precomputed OT distance matrices.
Trains on bkg + anomaly-augmented bkg; tests on bkg + real signals.
Ground space: 2D (eta, phi)

Usage:  python kNN_2D_anomalyaug.py
Output: results/JSON_Files/kNN_2D_anomalyaug.json
"""

import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_PATH = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
sys.path.insert(0, os.path.join(BASE_PATH, "functions"))
import centralFunctions as cf

# ====================== CONFIGURABLE PARAMETERS ======================
GROUND_SPACE = "2D"
N_EVENTS_PER_BLOCK = 10000
RANDOM_SEED = 100
VAL_FRACTION = 0.2
NEIGHBOR_LIST = list(range(3, int((2 * N_EVENTS_PER_BLOCK) ** 0.5), 2))

DIST_MAT_DIR = os.path.join(BASE_PATH, "data", "dist_mat", GROUND_SPACE)
OUTPUT_DIR = os.path.join(BASE_PATH, "results", "JSON_Files")
OUTPUT_JSON = "kNN_2D_anomalyaug.json"
SIG_ALIAS_LIST = ["sig_A", "sig_h0", "sig_hch", "sig_LQ"]
# ======================================================================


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


def knn_quick_search(train_matrix, train_labels, neighbor_list, val_fraction=0.2):
    """Find best k with a single holdout split (faster than GridSearchCV)."""
    n_total = len(train_labels)
    val_size = int(n_total * val_fraction)
    fit_size = n_total - val_size

    fit_matrix = train_matrix[:fit_size, :fit_size]
    val_matrix = train_matrix[fit_size:, :fit_size]
    fit_labels = train_labels[:fit_size]
    val_labels = train_labels[fit_size:]

    best_k, best_auc = neighbor_list[0], -1.0
    for k in tqdm(neighbor_list, desc="Searching best k"):
        knn = KNeighborsClassifier(n_neighbors=k, metric="precomputed")
        knn.fit(fit_matrix, fit_labels)
        pred = knn.predict_proba(val_matrix)[:, 1]
        auc = roc_auc_score(val_labels, pred)
        if auc > best_auc:
            best_auc = auc
            best_k = k
    return best_k


def main():
    np.random.seed(RANDOM_SEED)
    n = N_EVENTS_PER_BLOCK

    train_labels_base = np.array([0] * n + [1] * n)  # bkg vs aug_bkg
    test_labels_base = np.array([0] * n + [1] * n)   # bkg vs real sig

    print("Loading training blocks (bkg + aug_bkg)...")
    train_matrix = assemble_train_matrix()
    print(f"  shape: {train_matrix.shape}")

    perm_train = np.random.permutation(2 * n)
    train_matrix = train_matrix[perm_train][:, perm_train]
    train_labels = train_labels_base[perm_train]

    best_k = knn_quick_search(train_matrix, train_labels, NEIGHBOR_LIST, VAL_FRACTION)
    print(f"Best k: {best_k}")

    score_dict = {}
    avg_aucs, std_aucs = [], []

    for alias in SIG_ALIAS_LIST:
        print(f"\n{'=' * 60}")
        print(f"Testing against {alias}")
        print("=" * 60)

        test_matrix = assemble_test_matrix(alias)
        print(f"  test matrix shape: {test_matrix.shape}")

        perm_test = np.random.permutation(2 * n)
        test_matrix = test_matrix[perm_test][:, perm_train]
        test_labels = test_labels_base[perm_test]

        metric_dict, avg_auc, std_auc = cf.kNNPerformanceEvaluation(
            train_matrix, test_matrix, train_labels, test_labels, best_k
        )
        print(f"  AUC = {avg_auc:.4f} +/- {std_auc:.4f}")

        score_dict[alias] = metric_dict
        avg_aucs.append(avg_auc)
        std_aucs.append(std_auc)

    print(f"\n{'=' * 60}")
    print("Summary")
    print("=" * 60)
    for i, alias in enumerate(SIG_ALIAS_LIST):
        print(f"  {alias}: AUC = {avg_aucs[i]:.4f} +/- {std_aucs[i]:.4f}")

    converted = cf.transpose_and_convert_dict(score_dict)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, OUTPUT_JSON)
    cf.dump_json(converted, out_path)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
