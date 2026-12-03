"""Load the predetermined anomaly-detection hyperparameters."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path


CONFIG_PATH = Path(__file__).resolve().with_name("fixed_anomaly_hyperparameters.json")


@lru_cache(maxsize=1)
def load_fixed_anomaly_config():
    with CONFIG_PATH.open() as handle:
        config = json.load(handle)
    if config.get("schema_version") != 1:
        raise ValueError(f"Unsupported fixed-hyperparameter schema in {CONFIG_PATH}")
    return config


def fixed_knn_by_n(ground_space: str) -> dict[int, int]:
    ground_config = load_fixed_anomaly_config()["ground_spaces"][ground_space]
    return {
        int(n_events): int(methods["anomaly_knn"]["k"])
        for n_events, methods in ground_config.items()
    }


def fixed_svm_by_n(ground_space: str) -> tuple[float, dict[int, float]]:
    ground_config = load_fixed_anomaly_config()["ground_spaces"][ground_space]
    nu_values = {
        float(methods["one_class_svm"]["nu"])
        for methods in ground_config.values()
    }
    if len(nu_values) != 1:
        raise ValueError(f"Expected one fixed nu for {ground_space}, found {nu_values}")

    gamma_by_n = {
        int(n_events): float(methods["one_class_svm"]["gamma"])
        for n_events, methods in ground_config.items()
    }
    return nu_values.pop(), gamma_by_n
