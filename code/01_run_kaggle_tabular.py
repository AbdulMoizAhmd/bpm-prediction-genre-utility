import argparse
import gc
import json
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split

from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor


warnings.filterwarnings("ignore")


# -------------------------------------------------------------------
# Feature engineering
# -------------------------------------------------------------------

def add_engineered_features(df):
    """Add the extra features used by the engineered LightGBM model."""

    data = df.copy()

    # Avoid division/log problems for very small duration values
    duration = data["TrackDurationMs"].clip(lower=1.0)

    data["log_duration"] = np.log1p(duration)

    data["rhythm_energy"] = (
        data["RhythmScore"] * data["Energy"]
    )

    data["mood_energy"] = (
        data["MoodScore"] * data["Energy"]
    )

    data["rhythm_mood"] = (
        data["RhythmScore"] * data["MoodScore"]
    )

    data["acoustic_energy"] = (
        data["AcousticQuality"] * data["Energy"]
    )

    data["instrumental_vocal"] = (
        data["InstrumentalScore"] * data["VocalContent"]
    )

    data["loud_energy"] = (
        data["AudioLoudness"] * data["Energy"]
    )

    data["duration_energy"] = (
        duration / duration.median()
    ) * data["Energy"]

    data["rhythm_over_duration"] = (
        data["RhythmScore"] / (duration / 1000.0)
    )

    return data


# -------------------------------------------------------------------
# Helper functions
# -------------------------------------------------------------------

def rmse(y_true, y_pred):
    """Calculate root mean squared error."""

    return mean_squared_error(y_true, y_pred) ** 0.5


def evaluate_predictions(y_true, predictions):
    """Return the three metrics used in the project."""

    return {
        "RMSE": rmse(y_true, predictions),
        "MAE": mean_absolute_error(y_true, predictions),
        "R2": r2_score(y_true, predictions),
    }


def evaluate_model(name, model_builder, X, y, folds):
    """
    Run one model using the same five folds used by every other model.
    Returns out-of-fold predictions and fold-level results.
    """

    print(f"Running {name}")

    predictions = np.zeros(len(y))
    fold_results = []

    for fold_number, (train_idx, val_idx) in enumerate(folds, start=1):

        model = model_builder()

        start_time = time.perf_counter()

        model.fit(
            X.iloc[train_idx],
            y[train_idx]
        )

        val_predictions = model.predict(
            X.iloc[val_idx]
        )

        train_seconds = time.perf_counter() - start_time

        predictions[val_idx] = val_predictions

        fold_results.append({
            "Model": name,
            "Fold": fold_number,
            "RMSE": rmse(y[val_idx], val_predictions),
            "MAE": mean_absolute_error(
                y[val_idx],
                val_predictions
            ),
            "TrainSeconds": train_seconds,
        })

        del model
        gc.collect()

    return predictions, pd.DataFrame(fold_results)


# -------------------------------------------------------------------
# Main experiment
# -------------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        default="external/kaggle"
    )

    parser.add_argument(
        "--out-dir",
        default="data/kaggle"
    )

    parser.add_argument(
        "--fig-dir",
        default="figures"
    )

    parser.add_argument(
        "--submission",
        default="submission.csv"
    )

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.out_dir)
    figure_dir = Path(args.fig_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------
    # Load Kaggle data
    # ---------------------------------------------------------------

    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    sample_submission = pd.read_csv(
        data_dir / "sample_submission.csv"
    )

    target = "BeatsPerMinute"

    feature_columns = [
        column
        for column in train.columns
        if column not in ["id", target]
    ]

    X = train[feature_columns].copy()
    y = train[target].to_numpy()

    X_test = test[feature_columns].copy()

    # Extra features used by the engineered LightGBM model
    X_engineered = add_engineered_features(X)
    X_test_engineered = add_engineered_features(X_test)

    # ---------------------------------------------------------------
    # Five-fold cross-validation
    # ---------------------------------------------------------------

    kfold = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    folds = list(kfold.split(X))

    oof_predictions = {}
    all_fold_results = []

    # ---------------------------------------------------------------
    # Mean baseline
    # ---------------------------------------------------------------

    baseline_predictions = np.zeros(len(y))
    baseline_rows = []

    for fold_number, (train_idx, val_idx) in enumerate(
        folds,
        start=1
    ):

        # Only use the training part of each fold to calculate the mean
        fold_mean = y[train_idx].mean()

        baseline_predictions[val_idx] = fold_mean

        baseline_rows.append({
            "Model": "Mean baseline",
            "Fold": fold_number,
            "RMSE": rmse(
                y[val_idx],
                baseline_predictions[val_idx]
            ),
            "MAE": mean_absolute_error(
                y[val_idx],
                baseline_predictions[val_idx]
            ),
            "TrainSeconds": 0.0,
        })

    oof_predictions["Mean baseline"] = baseline_predictions

    all_fold_results.append(
        pd.DataFrame(baseline_rows)
    )

    # ---------------------------------------------------------------
    # Models
    # ---------------------------------------------------------------

    models = [

        (
            "Linear Regression",
            lambda: LinearRegression(),
            X
        ),

        (
            "HistGradientBoosting",
            lambda: HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=15,
                l2_regularization=1,
                random_state=42
            ),
            X
        ),

        (
            "LightGBM",
            lambda: LGBMRegressor(
                n_estimators=200,
                learning_rate=0.03,
                num_leaves=15,
                reg_lambda=5,
                random_state=42,
                verbosity=-1,
                n_jobs=-1
            ),
            X
        ),

        (
            "CatBoost",
            lambda: CatBoostRegressor(
                iterations=250,
                depth=6,
                learning_rate=0.03,
                l2_leaf_reg=5,
                loss_function="RMSE",
                verbose=False,
                random_seed=42,
                allow_writing_files=False,
                thread_count=-1
            ),
            X
        ),

        (
            "XGBoost",
            lambda: XGBRegressor(
                n_estimators=250,
                max_depth=4,
                learning_rate=0.03,
                subsample=0.9,
                colsample_bytree=0.9,
                reg_lambda=5,
                objective="reg:squarederror",
                random_state=42,
                n_jobs=-1,
                verbosity=0
            ),
            X
        ),

        (
            "Tuned HistGradientBoosting",
            lambda: HistGradientBoostingRegressor(
                max_iter=500,
                learning_rate=0.02,
                max_leaf_nodes=7,
                l2_regularization=10,
                min_samples_leaf=50,
                early_stopping=True,
                random_state=42
            ),
            X
        ),

        (
            "Engineered LightGBM",
            lambda: LGBMRegressor(
                n_estimators=200,
                learning_rate=0.03,
                num_leaves=15,
                reg_lambda=5,
                random_state=42,
                verbosity=-1,
                n_jobs=-1
            ),
            X_engineered
        ),
    ]

    for name, model_builder, model_data in models:

        predictions, fold_results = evaluate_model(
            name,
            model_builder,
            model_data,
            y,
            folds
        )

        oof_predictions[name] = predictions
        all_fold_results.append(fold_results)

    # ---------------------------------------------------------------
    # Final ensemble
    # ---------------------------------------------------------------

    oof_predictions["Final 50/50 ensemble"] = (
        0.5 * oof_predictions["Tuned HistGradientBoosting"]
        + 0.5 * oof_predictions["Engineered LightGBM"]
    )

    final_predictions = oof_predictions[
        "Final 50/50 ensemble"
    ]

    # ---------------------------------------------------------------
    # Overall model results
    # ---------------------------------------------------------------

    results = []

    for model_name, predictions in oof_predictions.items():

        metrics = evaluate_predictions(
            y,
            predictions
        )

        results.append({
            "Model": model_name,
            **metrics
        })

    results_df = (
        pd.DataFrame(results)
        .sort_values("RMSE")
    )

    results_df.to_csv(
        output_dir / "model_results_5fold.csv",
        index=False
    )

    pd.concat(all_fold_results).to_csv(
        output_dir / "fold_results.csv",
        index=False
    )

    # Save OOF predictions for later analysis
    safe_oof_names = {
        name.replace(" ", "_").replace("/", "_"): values
        for name, values in oof_predictions.items()
    }

    np.savez_compressed(
        output_dir / "oof_predictions.npz",
        **safe_oof_names
    )

    # ---------------------------------------------------------------
    # Correlation analysis
    # ---------------------------------------------------------------

    correlations = (
        train[feature_columns + [target]]
        .corr(numeric_only=True)[target]
        .drop(target)
        .sort_values()
    )

    correlations.to_csv(
        output_dir / "feature_correlations.csv",
        header=["PearsonCorrelation"]
    )

    # ---------------------------------------------------------------
    # Mutual information
    # ---------------------------------------------------------------

    rng = np.random.default_rng(42)

    sample_indices = rng.choice(
        len(X),
        size=min(80000, len(X)),
        replace=False
    )

    mutual_information = mutual_info_regression(
        X.iloc[sample_indices],
        y[sample_indices],
        random_state=42
    )

    pd.Series(
        mutual_information,
        index=feature_columns,
        name="MutualInformation"
    ).sort_values(
        ascending=False
    ).to_csv(
        output_dir / "mutual_information.csv"
    )

    # ---------------------------------------------------------------
    # Error by BPM range
    # ---------------------------------------------------------------

    bpm_bins = [
        -np.inf,
        80,
        100,
        120,
        140,
        160,
        np.inf
    ]

    bpm_labels = [
        "<80",
        "80-100",
        "100-120",
        "120-140",
        "140-160",
        ">=160"
    ]

    bpm_groups = pd.cut(
        y,
        bins=bpm_bins,
        labels=bpm_labels,
        right=False
    )

    range_results = []

    for label in bpm_labels:

        mask = np.asarray(
            bpm_groups == label
        )

        range_results.append({
            "BPM range": label,
            "N": mask.sum(),
            "RMSE": rmse(
                y[mask],
                final_predictions[mask]
            ),
            "MAE": mean_absolute_error(
                y[mask],
                final_predictions[mask]
            ),
            "Mean prediction": final_predictions[mask].mean(),
            "Mean actual": y[mask].mean()
        })

    error_by_range = pd.DataFrame(range_results)

    error_by_range.to_csv(
        output_dir / "error_by_bpm_range.csv",
        index=False
    )

    # ---------------------------------------------------------------
    # Permutation importance
    # ---------------------------------------------------------------

    X_train, X_val, y_train, y_val = train_test_split(
        X_engineered,
        y,
        test_size=0.2,
        random_state=42
    )

    importance_model = LGBMRegressor(
        n_estimators=200,
        learning_rate=0.03,
        num_leaves=15,
        reg_lambda=5,
        random_state=42,
        verbosity=-1,
        n_jobs=-1
    )

    importance_model.fit(
        X_train,
        y_train
    )

    importance_indices = (
        np.random.default_rng(7)
        .choice(
            len(X_val),
            size=min(20000, len(X_val)),
            replace=False
        )
    )

    perm_results = permutation_importance(
        importance_model,
        X_val.iloc[importance_indices],
        y_val[importance_indices],
        n_repeats=3,
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "Feature": X_engineered.columns,
        "RMSE increase": perm_results.importances_mean,
        "Std": perm_results.importances_std
    }).sort_values(
        "RMSE increase",
        ascending=False
    )

    importance_df.to_csv(
        output_dir / "permutation_importance.csv",
        index=False
    )

    # ---------------------------------------------------------------
    # Save summary numbers
    # ---------------------------------------------------------------

    summary = {
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "n_features": len(feature_columns),
        "missing_train": int(
            train.isna().sum().sum()
        ),
        "target_mean": float(y.mean()),
        "target_std": float(
            y.std(ddof=1)
        ),
        "target_min": float(y.min()),
        "target_max": float(y.max()),
        "final_oof_rmse": float(
            rmse(y, final_predictions)
        ),
        "final_oof_mae": float(
            mean_absolute_error(
                y,
                final_predictions
            )
        ),
        "final_oof_r2": float(
            r2_score(
                y,
                final_predictions
            )
        ),
        "baseline_oof_rmse": float(
            rmse(
                y,
                baseline_predictions
            )
        ),
        "oof_prediction_mean": float(
            final_predictions.mean()
        ),
        "oof_prediction_std": float(
            final_predictions.std(ddof=1)
        )
    }

    summary["absolute_rmse_gain_vs_baseline"] = (
        summary["baseline_oof_rmse"]
        - summary["final_oof_rmse"]
    )

    summary["relative_rmse_gain_pct"] = (
        100
        * summary["absolute_rmse_gain_vs_baseline"]
        / summary["baseline_oof_rmse"]
    )

    with open(
        output_dir / "summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=2
        )

    # ---------------------------------------------------------------
    # Figures
    # ---------------------------------------------------------------

    plt.figure(figsize=(7.2, 4.4))
    plt.hist(y, bins=60)
    plt.xlabel("Beats per minute")
    plt.ylabel("Songs")
    plt.title("Training Target Distribution")
    plt.tight_layout()
    plt.savefig(
        figure_dir / "target_distribution.png",
        dpi=180
    )
    plt.close()

    plt.figure(figsize=(7.2, 4.4))
    correlations.plot(kind="barh")
    plt.xlabel("Pearson correlation with BPM")
    plt.title("Near-Zero Marginal Linear Correlation")
    plt.tight_layout()
    plt.savefig(
        figure_dir / "correlation_bar.png",
        dpi=180
    )
    plt.close()

    plot_results = results_df.sort_values(
        "RMSE",
        ascending=False
    )

    plt.figure(figsize=(8.2, 4.8))
    plt.barh(
        plot_results["Model"],
        plot_results["RMSE"]
    )
    plt.xlabel("5-fold OOF RMSE")
    plt.title("Kaggle Model Comparison")
    plt.xlim(
        results_df["RMSE"].min() - 0.001,
        results_df["RMSE"].max() + 0.002
    )
    plt.tight_layout()
    plt.savefig(
        figure_dir / "model_comparison_rmse.png",
        dpi=180
    )
    plt.close()

    plot_sample = np.random.default_rng(4).choice(
        len(y),
        size=min(6000, len(y)),
        replace=False
    )

    plt.figure(figsize=(5.8, 5.4))
    plt.scatter(
        y[plot_sample],
        final_predictions[plot_sample],
        s=7,
        alpha=0.22
    )

    low = min(
        y[plot_sample].min(),
        final_predictions[plot_sample].min()
    )

    high = max(
        y[plot_sample].max(),
        final_predictions[plot_sample].max()
    )

    plt.plot(
        [low, high],
        [low, high],
        "--",
        linewidth=1
    )

    plt.xlabel("Actual BPM")
    plt.ylabel("OOF predicted BPM")
    plt.title("Actual vs Predicted BPM")
    plt.tight_layout()
    plt.savefig(
        figure_dir / "actual_vs_predicted.png",
        dpi=180
    )
    plt.close()

    plt.figure(figsize=(7, 4.4))
    plt.bar(
        error_by_range["BPM range"],
        error_by_range["MAE"]
    )
    plt.xlabel("Actual BPM range")
    plt.ylabel("OOF MAE")
    plt.title("Error by BPM Range")
    plt.tight_layout()
    plt.savefig(
        figure_dir / "error_by_bpm_range.png",
        dpi=180
    )
    plt.close()

    top_importance = (
        importance_df
        .head(10)
        .sort_values("RMSE increase")
    )

    plt.figure(figsize=(7.2, 4.5))
    plt.barh(
        top_importance["Feature"],
        top_importance["RMSE increase"]
    )
    plt.xlabel(
        "Increase in RMSE after permutation"
    )
    plt.title("Permutation Importance")
    plt.tight_layout()
    plt.savefig(
        figure_dir / "permutation_importance.png",
        dpi=180
    )
    plt.close()

    # ---------------------------------------------------------------
    # Train final models on all training rows
    # ---------------------------------------------------------------

    final_hgb = HistGradientBoostingRegressor(
        max_iter=500,
        learning_rate=0.02,
        max_leaf_nodes=7,
        l2_regularization=10,
        min_samples_leaf=50,
        early_stopping=True,
        random_state=42
    )

    final_lgbm = LGBMRegressor(
        n_estimators=200,
        learning_rate=0.03,
        num_leaves=15,
        reg_lambda=5,
        random_state=42,
        verbosity=-1,
        n_jobs=-1
    )

    final_hgb.fit(X, y)
    final_lgbm.fit(X_engineered, y)

    hgb_test_predictions = final_hgb.predict(
        X_test
    )

    lgbm_test_predictions = final_lgbm.predict(
        X_test_engineered
    )

    test_predictions = (
        0.5 * hgb_test_predictions
        + 0.5 * lgbm_test_predictions
    )

    submission = pd.DataFrame({
        sample_submission.columns[0]:
            test["id"].to_numpy(),
        target:
            test_predictions
    })

    submission.to_csv(
        args.submission,
        index=False
    )

    # ---------------------------------------------------------------
    # Final output
    # ---------------------------------------------------------------

    print()
    print(results_df.to_string(index=False))
    print()
    print(
        f"Saved final predictions to {args.submission}"
    )


if __name__ == "__main__":
    main()