"""Reusable anti-leakage auditor."""
from __future__ import annotations

import warnings

from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

AUC_THRESHOLD = 0.96
_PREPROC_HINTS = ("imputer", "scaler", "selector", "select", "sampler", "smote",
                  "pca", "variancethreshold", "transformer", "rfe")


def assert_patient_disjoint(train_ids, test_ids) -> None:
    overlap = set(map(str, train_ids)) & set(map(str, test_ids))
    if overlap:
        raise ValueError(
            f"Patient leakage: {len(overlap)} overlapping IDs, e.g. {sorted(overlap)[:5]}")


def get_group_cv(n_splits: int = 5, random_state: int = 42) -> StratifiedGroupKFold:
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def assert_pipeline_only(estimator) -> None:
    """Estimator must be a Pipeline; its final step must be the only non-preprocessing step."""
    if not isinstance(estimator, (Pipeline, ImbPipeline)):
        raise ValueError(
            f"{type(estimator).__name__} is not a Pipeline; preprocessing must be inside "
            "sklearn/imblearn Pipeline to avoid leakage.")
    for name, step in estimator.steps[:-1]:
        if step is None or step == "passthrough":
            continue
        if not (hasattr(step, "transform") or hasattr(step, "fit_resample")):
            raise ValueError(f"Intermediate step '{name}' is not a transformer/sampler.")


def audit_auc_suspicion(auc_score: float, split_name: str) -> str:
    if auc_score > AUC_THRESHOLD:
        msg = (f"CRITICAL_LEAKAGE_ALERT: AUC={auc_score:.3f} on '{split_name}' "
               f"exceeds {AUC_THRESHOLD}")
        warnings.warn(msg, stacklevel=2)
        return "CRITICAL_LEAKAGE_ALERT"
    return "OK"
