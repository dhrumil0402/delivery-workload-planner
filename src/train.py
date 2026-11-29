"""Train the final models on all 60 days and save them to models/.

Run `python -m src.train`. Two models are saved:

- honest: the model the app uses by default (calendar only)
- what_if: the optional scenario model (calendar + sector orders)

Each one gets a .joblib file (the fitted model) and a .json file (what it
uses and how well it did in cross-validation). The app loads these files;
it never retrains.
"""

import json
from datetime import date

import joblib

from src.data import PROJECT_ROOT, get_features, get_target, load_processed
from src.evaluate import N_REPEATS, N_SPLITS, cross_validate
from src.models import WeekdayMeanBaseline, linear_regression

MODELS_DIR = PROJECT_ROOT / "models"

# Phase 4 choice (see docs/learning_notes.md). The weekday average ties the
# best honest model on MAE and is the simplest, so it is the final model.
FINAL_MODELS = {
    "honest": {
        "name": "weekday average",
        "model": WeekdayMeanBaseline(),
        "feature_set": "honest",
        "note": "Takes both calendar columns as input but only uses day_of_week.",
        "reason": (
            "No honest model beats the weekday average: linear regression is "
            "127 orders better on MAE but wins only 26 of 50 folds, and is worse "
            "on RMSE and R². The simplest model that performs as well is kept."
        ),
    },
    "what_if": {
        "name": "linear regression (what-if)",
        "model": linear_regression(),
        "feature_set": "what_if",
        "reason": (
            "Best what-if model: 11,229 orders lower MAE than the random forest, "
            "better in 44 of 50 folds. Only for the 'if the planner already knew "
            "the sector orders' scenario."
        ),
    },
}


def model_path(key):
    return MODELS_DIR / f"{key}_model.joblib"


def metadata_path(key):
    return MODELS_DIR / f"{key}_model.json"


def train_and_save(key, df):
    """Cross-validate, fit on all rows, save the model and its metadata."""
    spec = FINAL_MODELS[key]
    scores = cross_validate(spec["model"], df, spec["feature_set"])

    X = get_features(df, spec["feature_set"])
    model = spec["model"].fit(X, get_target(df))

    metadata = {
        "name": spec["name"],
        "model_type": type(model).__name__,
        "feature_set": spec["feature_set"],
        "features": list(X.columns),
        "cv_mae_mean": round(scores["mae_mean"], 1),
        "cv_mae_std": round(scores["mae_std"], 1),
        "cv_rmse_mean": round(scores["rmse_mean"], 1),
        "cv_r2_mean": round(scores["r2_mean"], 3),
        "evaluation": f"repeated k-fold ({N_SPLITS} folds x {N_REPEATS} repeats)",
        "training_rows": len(X),
        "training_date": date.today().isoformat(),
        "reason": spec["reason"],
    }
    if "note" in spec:
        metadata["note"] = spec["note"]

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, model_path(key))
    metadata_path(key).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model, metadata


def load_model(key):
    """Load a saved model and its metadata, e.g. load_model('honest')."""
    model = joblib.load(model_path(key))
    metadata = json.loads(metadata_path(key).read_text(encoding="utf-8"))
    return model, metadata


if __name__ == "__main__":
    data = load_processed()
    for key in FINAL_MODELS:
        _, info = train_and_save(key, data)
        print(f"{key}: {info['name']}, features {info['features']}, "
              f"CV MAE {info['cv_mae_mean']:,.0f} +/- {info['cv_mae_std']:,.0f}")
