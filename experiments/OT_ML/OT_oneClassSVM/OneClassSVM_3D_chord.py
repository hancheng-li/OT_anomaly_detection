"""
OneClassSVM anomaly detection using precomputed OT distance matrices.
Trains only on bkg events; tests on bkg + real signals.
Ground space: 3D chord distance

Uses one predetermined gamma per N and fixed nu=0.2 for every repeat.

Usage:  python OneClassSVM_3D_chord.py --n-events 100 500 1000 2000
Outputs (in results/JSON_Files/):
  - OneClassSVM_3D_chord_N100.json, ..., OneClassSVM_3D_chord_N2000.json
  - OneClassSVM_3D_chord_f1_scores_N100.json, ..., OneClassSVM_3D_chord_f1_scores_N2000.json
"""

import argparse
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_PATH = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
OT_ML_PATH = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, os.path.join(BASE_PATH, "functions"))
sys.path.insert(0, OT_ML_PATH)
import centralFunctions as cf
from fixed_anomaly_config import fixed_svm_by_n

# ====================== CONFIGURABLE PARAMETERS ======================
GROUND_SPACE = "3D_chord"
N_EVENTS_PER_BLOCK = 10000
STATISTICS_LIST = [100, 500, 1000, 2000]
N_INDEPENDENT_SPLITS = 5
NU, GAMMA_BY_N = fixed_svm_by_n(GROUND_SPACE)

DIST_MAT_DIR = os.path.join(BASE_PATH, "data", "dist_mat", GROUND_SPACE)
OUTPUT_DIR = os.path.join(BASE_PATH, "results", "JSON_Files")
OUTPUT_JSON = "OneClassSVM_3D_chord.json"
OUTPUT_F1_JSON = "OneClassSVM_3D_chord_f1_scores.json"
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


def load_block(name1, name2, split, mmap_mode=None):
    path = os.path.join(DIST_MAT_DIR, f"{name1}_{name2}_{GROUND_SPACE}_{split}.npy")
    return np.load(path, mmap_mode=mmap_mode)


def output_path_for_statistics(filename, stat_n):
    base, ext = os.path.splitext(filename)
    return os.path.join(OUTPUT_DIR, f"{base}_N{stat_n}{ext}")


def get_independent_indices(stat_n):
    """Return 5 disjoint bkg index arrays, each of length stat_n."""
    split_stride = N_EVENTS_PER_BLOCK // N_INDEPENDENT_SPLITS
    if stat_n > split_stride:
        raise ValueError(
            f"stat_n={stat_n} exceeds split stride={split_stride}; sets would overlap"
        )

    indices = []
    for split_id in range(N_INDEPENDENT_SPLITS):
        start = split_id * split_stride
        end = start + stat_n
        indices.append(np.arange(start, end))
    return indices


def main(statistics_list=None):
    statistics_list = STATISTICS_LIST if statistics_list is None else statistics_list
    # ---- Load blocks as memmaps to avoid large RAM spikes ----
    print("Loading train/test distance blocks...")
    bkg_train_train = load_block("bkg", "bkg", "train", mmap_mode="r")
    bkg_test_to_bkg_train = load_block("bkg", "bkg", "test", mmap_mode="r").T

    sig_test_to_bkg_train = {
        alias: load_block("bkg", alias, "test", mmap_mode="r").T
        for alias in SIG_ALIAS_LIST
    }

    print(f"  bkg_train_train shape: {bkg_train_train.shape}")
    print(f"  bkg_test_to_bkg_train shape: {bkg_test_to_bkg_train.shape}")

    for stat_n in statistics_list:
        gamma = GAMMA_BY_N[stat_n]
        print(f"\n{'=' * 60}")
        print(f"Evaluating statistics size N={stat_n}")
        print("=" * 60)

        split_indices = get_independent_indices(stat_n)

        ROC_metrics = {}
        aucs = np.zeros((N_INDEPENDENT_SPLITS, len(SIG_ALIAS_LIST)))
        f1_scores = np.zeros((N_INDEPENDENT_SPLITS, len(SIG_ALIAS_LIST)))

        for j, idx in enumerate(split_indices):
            ROC_metrics[f"repeat{j}"] = {}

            train_matrix = bkg_train_train[np.ix_(idx, idx)]
            print(f"split {j}: fit={len(idx)} fixed nu={NU} gamma={gamma}")

            fold_bkg = bkg_test_to_bkg_train[np.ix_(idx, idx)]

            for i, alias in enumerate(SIG_ALIAS_LIST):
                fold_sig = sig_test_to_bkg_train[alias][np.ix_(idx, idx)]
                fold_matrix = np.vstack([fold_bkg, fold_sig])
                fold_labels = np.array([1] * stat_n + [-1] * stat_n)

                auc, f1, roc = cf.OneClassSVM_with_distance_matrix(
                    train_matrix, fold_matrix, fold_labels, gamma, NU
                )
                ROC_metrics[f"repeat{j}"][alias] = roc
                aucs[j, i] = auc
                f1_scores[j, i] = f1

            print(
                "  " + ", ".join(
                    f"{SIG_ALIAS_LIST[i]}={aucs[j, i]:.4f}" for i in range(len(SIG_ALIAS_LIST))
                )
            )

        print(f"\n{'=' * 60}")
        print(f"Summary for N={stat_n}")
        print("=" * 60)
        for i, alias in enumerate(SIG_ALIAS_LIST):
            m_auc, s_auc = np.mean(aucs[:, i]), np.std(aucs[:, i])
            m_f1, s_f1 = np.mean(f1_scores[:, i]), np.std(f1_scores[:, i])
            print(
                f"  {alias}: AUC = {m_auc:.4f} +/- {s_auc:.4f}  "
                f"F1 = {m_f1:.4f} +/- {s_f1:.4f}"
            )

        # Save ROC JSON as repeat -> signal_type to match OT_anomaly_kNN format.
        converted = {
            repeat: {
                alias: [metrics[0]] + [arr.tolist() for arr in metrics[1:]]
                for alias, metrics in per_signal.items()
            }
            for repeat, per_signal in ROC_metrics.items()
        }
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        roc_path = output_path_for_statistics(OUTPUT_JSON, stat_n)
        cf.dump_json(converted, roc_path)
        print(f"ROC metrics saved to {roc_path}")

        # Save F1 JSON as repeat -> signal_type to match OT_anomaly_kNN format.
        f1_dict = {
            f"repeat{j}": {
                alias: f1_scores[j, i].tolist() for i, alias in enumerate(SIG_ALIAS_LIST)
            }
            for j in range(N_INDEPENDENT_SPLITS)
        }
        f1_path = output_path_for_statistics(OUTPUT_F1_JSON, stat_n)
        cf.dump_json(f1_dict, f1_path)
        print(f"F1 scores saved to {f1_path}")


if __name__ == "__main__":
    main(parse_args().n_events)
