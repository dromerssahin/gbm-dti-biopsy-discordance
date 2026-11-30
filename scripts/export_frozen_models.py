"""Export prediction parameters from trusted, locally generated research models."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np

# Resolve the custom estimator classes used by the locally generated artifacts.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def json_value(value):
    """Encode parameters without serializing Python object state."""
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, (tuple, list)):
        return [json_value(element) for element in value]
    if isinstance(value, dict):
        return {str(name): json_value(element) for name, element in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported model parameter type {type(value).__name__}")


def attributes(obj, names):
    return {name: json_value(getattr(obj, name)) for name in names if hasattr(obj, name)}


def export_step(obj, model_dir, model_id):
    kind = type(obj).__name__
    fixed_attributes = {
        "SimpleImputer": ("statistics_", "n_features_in_", "feature_names_in_"),
        "RobustScaler": ("center_", "scale_", "n_features_in_", "feature_names_in_"),
        "StandardScaler": ("mean_", "var_", "scale_", "n_features_in_", "feature_names_in_"),
        "VarianceThreshold": ("variances_", "n_features_in_", "feature_names_in_"),
        "VarianceFilter": ("keep_mask_",),
        "CollinearityPruner": ("keep_mask_",),
        "LogisticRegression": ("coef_", "intercept_", "classes_", "n_features_in_", "feature_names_in_"),
        "SpineFeaturePreprocessor": ("keep_indices_", "selected_features_"),
        "TierFeaturePreprocessor": ("selected_feature_names_",),
        "LGBMClassifier": ("classes_", "n_features_in_", "feature_name_"),
        "XGBClassifier": ("classes_", "n_features_in_"),
        "PenalizedCoxEstimator": ("coef_", "best_params_"),
        "TunedLogisticEstimator": ("best_params_",),
        "TunedXGBClassifier": ("best_params_",),
    }
    if kind == "Pipeline":
        return {"type": kind, "steps": [
            {"name": name, **export_step(step, model_dir, model_id)}
            for name, step in obj.steps
        ]}
    if kind == "GridSearchCV":
        return {"type": kind, "best_parameters": json_value(obj.best_params_),
                "estimator": export_step(obj.best_estimator_, model_dir, model_id)}
    fitted = attributes(obj, fixed_attributes[kind])
    if kind == "PenalizedCoxEstimator":
        params = attributes(obj, ("random_state", "l1_grid", "pen_grid"))
    else:
        params = json_value(obj.get_params(deep=False))
    result = {"type": kind, "hyperparameters": params, "fitted": fitted}

    if kind == "SimpleImputer" and obj.indicator_ is not None:
        fitted["missing_indicator_features"] = json_value(obj.indicator_.features_)
    if kind == "SpineFeaturePreprocessor":
        fitted["output_feature_names"] = json_value(obj.get_feature_names_out())
        for name in ("imputer_", "scaler_"):
            fitted[name] = export_step(getattr(obj, name), model_dir, model_id)
    if kind == "TierFeaturePreprocessor":
        for name in ("m0_state_", "rad_state_", "disc_state_"):
            block = getattr(obj, name)
            fitted[name] = {
                key: export_step(value, model_dir, model_id) if key in {"imp", "vt", "sc"}
                else json_value(value)
                for key, value in block.items()
            }
    if kind in {"TunedLogisticEstimator", "TunedXGBClassifier"}:
        result["estimator"] = export_step(obj.model_, model_dir, model_id)
    if kind == "PenalizedCoxEstimator":
        # The event-indexed Breslow staircase and lifelines training tables are private.
        center = obj.model_._norm_mean.to_numpy()
        fitted["center"] = json_value(center)
        fitted["intercept"] = float(-center @ obj.coef_)
        verify_scores(obj, fitted, survival=True)
    if kind == "LogisticRegression":
        verify_scores(obj, fitted, survival=False)
    if kind in {"LGBMClassifier", "XGBClassifier"}:
        result["tree_file"] = export_tree(obj, model_dir, model_id)
    return result


def verify_scores(obj, fitted, *, survival):
    weights = np.asarray(fitted["coef_"])
    X = np.random.default_rng(42).normal(size=(8, weights.shape[-1]))
    if survival:
        actual = X @ weights + fitted["intercept"]
        expected = obj.predict(X)
    else:
        actual = X @ weights.T + fitted["intercept_"]
        expected = obj.decision_function(X)
    np.testing.assert_allclose(actual.reshape(expected.shape), expected, atol=1e-9)


def export_tree(obj, model_dir, model_id):
    name = f"{model_id}.json"
    path = model_dir / "trees" / name
    path.parent.mkdir(exist_ok=True)
    X = np.random.default_rng(42).normal(size=(8, obj.n_features_in_))
    if type(obj).__name__ == "LGBMClassifier":
        from lightgbm import Booster

        booster = obj.booster_
        model_text = booster.model_to_string()
        restored = Booster(model_str=model_text)
        np.testing.assert_allclose(restored.predict(X), booster.predict(X), atol=1e-12)
        write_json(path, {"format": "LightGBM native model", "lines": model_text.splitlines()})
    else:
        from xgboost import Booster, DMatrix

        booster = obj.get_booster()
        payload = booster.save_raw(raw_format="json")
        # Use only the serialized learner, which contains the fitted trees and objective.
        model = json.loads(payload)
        restored = Booster()
        restored.load_model(payload)
        matrix = DMatrix(X, feature_names=booster.feature_names)
        np.testing.assert_allclose(restored.predict(matrix), booster.predict(matrix), atol=1e-12)
        write_json(path, model, compact=True)
    return f"trees/{name}"


def write_json(path, payload, *, compact=False):
    path.write_text(json.dumps(payload, indent=None if compact else 2,
                               separators=(",", ":") if compact else None,
                               allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def freeze_metadata(directory):
    metadata = {}
    for manifest in sorted(directory.glob("phase3a*manifest.json")):
        doc = json.loads(manifest.read_text(encoding="utf-8"))
        rows = doc.get("models", [])
        if isinstance(rows, dict):
            rows = list(rows.values())
        for row in rows:
            filename = row.get("file", row.get("model_file"))
            if filename:
                metadata[Path(filename).stem] = {
                    key: row[key] for key in ("sha256", "feature_names", "features")
                    if key in row
                }
        for row in doc.get("frozen_supplement", {}).values():
            metadata[Path(row["path"]).stem] = {"sha256": row["sha256"]}
        for filename, digest in doc.get("sha256_checksums", {}).items():
            if filename.endswith(".joblib"):
                metadata[Path(filename).stem] = {"sha256": digest}
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local directory of trusted, fitted .joblib models")
    parser.add_argument("output", type=Path, help="New or empty output directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("The output directory must be empty.")
    artifacts = sorted(args.source.glob("*.joblib"))
    if not artifacts:
        parser.error("No locally fitted .joblib models found.")
    metadata = freeze_metadata(args.source)
    model_records = {}
    parameter_dir = args.output / "parameters"
    parameter_dir.mkdir()
    source_digests = {}

    for file in artifacts:
        model_id = file.stem
        digest = sha256(file)
        reference = metadata.get(model_id, {})
        if reference.get("sha256", digest) != digest:
            raise ValueError(f"The training freeze digest differs for {file.name}")
        source_digests[file.name] = digest
        record = export_step(joblib.load(file), args.output, model_id)
        columns = reference.get("feature_names", reference.get("features"))
        if columns is not None:
            record["input_feature_names"] = columns
        relative = Path("parameters") / f"{model_id}.json"
        write_json(args.output / relative, record)
        model_records[model_id] = relative.as_posix()

    parameters = args.output / "frozen_model_parameters.json"
    write_json(parameters, {"schema_version": 1, "models": model_records})
    files = sorted(args.output.rglob("*.json"))
    manifest = {
        "algorithm": "SHA-256",
        "public_files": {file.relative_to(args.output).as_posix(): sha256(file) for file in files},
        "source_model_digests": source_digests,
    }
    manifest_path = args.output / "sha256_manifest.json"
    write_json(manifest_path, manifest)
    with (args.output / "SHA256SUMS").open("w", encoding="utf-8") as checksums:
        for relative, digest in sorted({**manifest["public_files"], manifest_path.name: sha256(manifest_path)}.items()):
            checksums.write(f"{digest}  {relative}\n")
    print(f"Exported {len(model_records)} frozen models")


if __name__ == "__main__":
    main()
