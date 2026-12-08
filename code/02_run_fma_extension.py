import argparse
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier, LGBMRegressor

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


warnings.filterwarnings("ignore")

RANDOM_STATE = 42


# ---------------------------------------------------------------
# Load and prepare FMA data
# ---------------------------------------------------------------

def load_fma_data(metadata_folder):
    """
    Load the three FMA files used in this project:
    features.csv, echonest.csv and tracks.csv.
    """

    features = pd.read_csv(
        metadata_folder / "features.csv",
        index_col=0,
        header=[0, 1, 2]
    )

    echonest = pd.read_csv(
        metadata_folder / "echonest.csv",
        index_col=0,
        header=[0, 1, 2]
    )

    tracks = pd.read_csv(
        metadata_folder / "tracks.csv",
        index_col=0,
        header=[0, 1]
    )

    # Make sure track IDs are numeric
    for dataframe in [features, echonest, tracks]:

        dataframe.index = pd.to_numeric(
            dataframe.index,
            errors="coerce"
        )

        dataframe.dropna(
            axis=0,
            how="all",
            inplace=True
        )

        dataframe.index = dataframe.index.astype(int)

    return features, echonest, tracks


def find_fma_column(dataframe, column_name):
    """
    FMA uses multi-level column names.
    This finds the column whose final name matches what we need.
    """

    matches = [
        column
        for column in dataframe.columns
        if str(column[-1]).strip().lower()
        == column_name.lower()
    ]

    if len(matches) == 1:
        return matches[0]

    # Tempo is normally stored inside Echo Nest audio features
    preferred_matches = [
        column
        for column in matches
        if any(
            str(level).lower() == "audio_features"
            for level in column
        )
    ]

    if len(preferred_matches) == 1:
        return preferred_matches[0]

    raise KeyError(
        f"Could not find a unique column named {column_name}"
    )


def prepare_audio_features(features):
    """
    Keep the mean and standard deviation summaries
    of FMA audio-derived features.
    """

    statistics_to_keep = {"mean", "std"}

    selected_columns = [
        column
        for column in features.columns
        if len(column) >= 2
        and str(column[1]).lower() in statistics_to_keep
    ]

    X = features.loc[:, selected_columns].copy()

    # Flatten FMA's multi-level column names
    X.columns = [
        "__".join(str(part) for part in column)
        for column in X.columns
    ]

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Drop columns that contain no useful variation
    X = X.dropna(
        axis=1,
        how="all"
    )

    unique_counts = X.nunique(
        dropna=True
    )

    X = X.loc[
        :,
        unique_counts > 1
    ]

    return X


# ---------------------------------------------------------------
# Stage II: Tempo regression
# ---------------------------------------------------------------

def calculate_rmse(y_true, y_pred):
    return mean_squared_error(
        y_true,
        y_pred
    ) ** 0.5


def run_tempo_models(X, y):
    """
    Compare several regression models using the same
    five cross-validation folds.
    """

    kfold = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    model_builders = {

        "Ridge": lambda: Pipeline([
            (
                "impute",
                SimpleImputer(strategy="median")
            ),
            (
                "scale",
                StandardScaler()
            ),
            (
                "model",
                Ridge(alpha=10.0)
            ),
        ]),

        "LightGBM": lambda: Pipeline([
            (
                "impute",
                SimpleImputer(strategy="median")
            ),
            (
                "model",
                LGBMRegressor(
                    n_estimators=450,
                    learning_rate=0.025,
                    num_leaves=15,
                    min_child_samples=30,
                    reg_lambda=5.0,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    verbosity=-1
                )
            ),
        ]),

        "ExtraTrees": lambda: Pipeline([
            (
                "impute",
                SimpleImputer(strategy="median")
            ),
            (
                "model",
                ExtraTreesRegressor(
                    n_estimators=300,
                    min_samples_leaf=3,
                    max_features=0.8,
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            ),
        ]),
    }

    y_values = y.to_numpy(
        dtype=float
    )

    baseline_predictions = np.zeros(
        len(y_values)
    )

    model_predictions = {
        name: np.zeros(len(y_values))
        for name in model_builders
    }

    fold_results = []

    for fold_number, (train_idx, val_idx) in enumerate(
        kfold.split(X),
        start=1
    ):

        # Baseline uses only the training fold mean
        fold_mean = np.mean(
            y_values[train_idx]
        )

        baseline_predictions[val_idx] = fold_mean

        fold_results.append({
            "Fold": fold_number,
            "Model": "Mean baseline",
            "RMSE": calculate_rmse(
                y_values[val_idx],
                baseline_predictions[val_idx]
            )
        })

        # Run every model on the same train/validation split
        for name, build_model in model_builders.items():

            model = build_model()

            model.fit(
                X.iloc[train_idx],
                y_values[train_idx]
            )

            predictions = model.predict(
                X.iloc[val_idx]
            )

            model_predictions[name][val_idx] = predictions

            fold_results.append({
                "Fold": fold_number,
                "Model": name,
                "RMSE": calculate_rmse(
                    y_values[val_idx],
                    predictions
                )
            })

    # Average LightGBM and ExtraTrees predictions
    ensemble_predictions = (
        0.5 * model_predictions["LightGBM"]
        + 0.5 * model_predictions["ExtraTrees"]
    )

    all_predictions = {
        "Mean baseline": baseline_predictions,
        **model_predictions,
        "LightGBM + ExtraTrees": ensemble_predictions,
    }

    overall_results = []

    for model_name, predictions in all_predictions.items():

        overall_results.append({
            "Model": model_name,
            "RMSE": calculate_rmse(
                y_values,
                predictions
            ),
            "MAE": mean_absolute_error(
                y_values,
                predictions
            ),
            "R2": r2_score(
                y_values,
                predictions
            ),
        })

    results_df = (
        pd.DataFrame(overall_results)
        .sort_values("RMSE")
        .reset_index(drop=True)
    )

    fold_results_df = pd.DataFrame(
        fold_results
    )

    return (
        results_df,
        fold_results_df,
        all_predictions
    )


# ---------------------------------------------------------------
# Stage III: Genre comparison
# ---------------------------------------------------------------

def run_genre_comparison(X, tempo, genres):
    """
    Compare genre classification with and without BPM.
    Everything else stays the same.
    """

    # Very small genre classes are not suitable for 5-fold CV
    class_counts = genres.value_counts()

    valid_genres = class_counts[
        class_counts >= 25
    ].index

    valid_rows = genres.isin(
        valid_genres
    )

    X = X.loc[valid_rows].copy()

    tempo = tempo.loc[
        valid_rows
    ].astype(float)

    genres = genres.loc[
        valid_rows
    ].astype(str)

    stratified_folds = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    experiments = [
        ("Logistic Regression", False),
        ("Logistic Regression + BPM", True),
        ("LightGBM", False),
        ("LightGBM + BPM", True),
    ]

    predictions = {
        name: np.empty(
            len(genres),
            dtype=object
        )
        for name, _ in experiments
    }

    fold_results = []

    for fold_number, (train_idx, val_idx) in enumerate(
        stratified_folds.split(X, genres),
        start=1
    ):

        for model_name, add_bpm in experiments:

            X_train = X.iloc[
                train_idx
            ].copy()

            X_val = X.iloc[
                val_idx
            ].copy()

            # For the BPM versions, add tempo as one extra feature
            if add_bpm:

                X_train["BPM"] = tempo.iloc[
                    train_idx
                ].to_numpy()

                X_val["BPM"] = tempo.iloc[
                    val_idx
                ].to_numpy()

            if model_name.startswith("Logistic"):

                model = Pipeline([
                    (
                        "impute",
                        SimpleImputer(
                            strategy="median"
                        )
                    ),
                    (
                        "scale",
                        StandardScaler()
                    ),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=2500,
                            class_weight="balanced",
                            C=1.0,
                            n_jobs=-1
                        )
                    ),
                ])

            else:

                model = Pipeline([
                    (
                        "impute",
                        SimpleImputer(
                            strategy="median"
                        )
                    ),
                    (
                        "model",
                        LGBMClassifier(
                            n_estimators=350,
                            learning_rate=0.035,
                            num_leaves=15,
                            reg_lambda=5.0,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                            verbosity=-1
                        )
                    ),
                ])

            model.fit(
                X_train,
                genres.iloc[train_idx]
            )

            fold_predictions = model.predict(
                X_val
            )

            predictions[
                model_name
            ][val_idx] = fold_predictions

            fold_results.append({
                "Fold": fold_number,
                "Model": model_name,
                "Accuracy": accuracy_score(
                    genres.iloc[val_idx],
                    fold_predictions
                ),
                "MacroF1": f1_score(
                    genres.iloc[val_idx],
                    fold_predictions,
                    average="macro"
                ),
            })

    overall_results = []

    for model_name, _ in experiments:

        model_predictions = predictions[
            model_name
        ]

        overall_results.append({
            "Model": model_name,
            "Accuracy": accuracy_score(
                genres,
                model_predictions
            ),
            "MacroF1": f1_score(
                genres,
                model_predictions,
                average="macro"
            ),
        })

    return (
        pd.DataFrame(overall_results),
        pd.DataFrame(fold_results),
        genres
    )


# ---------------------------------------------------------------
# Main program
# ---------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "FMA tempo prediction and genre comparison"
        )
    )

    parser.add_argument(
        "--meta-dir",
        default="external/fma_metadata"
    )

    parser.add_argument(
        "--out-dir",
        default="data/fma"
    )

    parser.add_argument(
        "--fig-dir",
        default="figures"
    )

    args = parser.parse_args()

    metadata_folder = Path(
        args.meta_dir
    ).resolve()

    output_folder = Path(
        args.out_dir
    ).resolve()

    figure_folder = Path(
        args.fig_dir
    ).resolve()

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    figure_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    required_files = [
        metadata_folder / "features.csv",
        metadata_folder / "echonest.csv",
        metadata_folder / "tracks.csv",
    ]

    missing_files = [
        file
        for file in required_files
        if not file.exists()
    ]

    if missing_files:

        print(
            "FMA metadata files are missing."
        )

        print(
            "Run code/00_download_fma_metadata.py first."
        )

        for file in missing_files:
            print(" -", file)

        return

    # ---------------------------------------------------------------
    # Load FMA data
    # ---------------------------------------------------------------

    features, echonest, tracks = load_fma_data(
        metadata_folder
    )

    audio_features = prepare_audio_features(
        features
    )

    tempo_column = find_fma_column(
        echonest,
        "tempo"
    )

    tempo = pd.to_numeric(
        echonest[tempo_column],
        errors="coerce"
    ).rename("tempo")

    # ---------------------------------------------------------------
    # Stage II: tempo prediction
    # ---------------------------------------------------------------

    tempo_ids = (
        audio_features.index
        .intersection(
            tempo.dropna().index
        )
    )

    X_tempo = audio_features.loc[
        tempo_ids
    ]

    y_tempo = tempo.loc[
        tempo_ids
    ]

    # Keep a reasonable tempo range
    valid_tempo = y_tempo.between(
        40,
        250
    )

    X_tempo = X_tempo.loc[
        valid_tempo
    ]

    y_tempo = y_tempo.loc[
        valid_tempo
    ]

    tempo_results, tempo_fold_results, tempo_predictions = (
        run_tempo_models(
            X_tempo,
            y_tempo
        )
    )

    tempo_results.to_csv(
        output_folder / "fma_tempo_model_results.csv",
        index=False
    )

    tempo_fold_results.to_csv(
        output_folder / "fma_tempo_fold_results.csv",
        index=False
    )

    best_tempo_model = str(
        tempo_results.iloc[0]["Model"]
    )

    best_tempo_predictions = (
        tempo_predictions[
            best_tempo_model
        ]
    )

    pd.DataFrame({
        "track_id": X_tempo.index,
        "tempo": y_tempo.to_numpy(),
        "oof_prediction":
            best_tempo_predictions
    }).to_csv(
        output_folder
        / "fma_tempo_oof_predictions.csv",
        index=False
    )

    # ---------------------------------------------------------------
    # Stage III: genre comparison
    # ---------------------------------------------------------------

    genre_column = (
        "track",
        "genre_top"
    )

    if genre_column not in tracks.columns:
        raise KeyError(
            "Could not find the FMA genre column."
        )

    genres = tracks[
        genre_column
    ].astype("string")

    genre_ids = (
        audio_features.index
        .intersection(
            tempo.dropna().index
        )
        .intersection(
            genres.dropna().index
        )
    )

    X_genre = audio_features.loc[
        genre_ids
    ]

    genre_tempo = tempo.loc[
        genre_ids
    ]

    genre_labels = genres.loc[
        genre_ids
    ]

    valid_genre_tempo = genre_tempo.between(
        40,
        250
    )

    X_genre = X_genre.loc[
        valid_genre_tempo
    ]

    genre_tempo = genre_tempo.loc[
        valid_genre_tempo
    ]

    genre_labels = genre_labels.loc[
        valid_genre_tempo
    ]

    genre_results, genre_fold_results, genres_used = (
        run_genre_comparison(
            X_genre,
            genre_tempo,
            genre_labels
        )
    )

    genre_results.to_csv(
        output_folder
        / "fma_genre_ablation_results.csv",
        index=False
    )

    genre_fold_results.to_csv(
        output_folder
        / "fma_genre_fold_results.csv",
        index=False
    )

    # ---------------------------------------------------------------
    # Summary values
    # ---------------------------------------------------------------

    def get_metric(
        model_name,
        column_name
    ):

        return float(
            genre_results.loc[
                genre_results["Model"]
                == model_name,
                column_name
            ].iloc[0]
        )

    genre_changes = {

        "logreg_accuracy_delta_with_bpm":
            get_metric(
                "Logistic Regression + BPM",
                "Accuracy"
            )
            - get_metric(
                "Logistic Regression",
                "Accuracy"
            ),

        "logreg_macro_f1_delta_with_bpm":
            get_metric(
                "Logistic Regression + BPM",
                "MacroF1"
            )
            - get_metric(
                "Logistic Regression",
                "MacroF1"
            ),

        "lgbm_accuracy_delta_with_bpm":
            get_metric(
                "LightGBM + BPM",
                "Accuracy"
            )
            - get_metric(
                "LightGBM",
                "Accuracy"
            ),

        "lgbm_macro_f1_delta_with_bpm":
            get_metric(
                "LightGBM + BPM",
                "MacroF1"
            )
            - get_metric(
                "LightGBM",
                "MacroF1"
            ),
    }

    baseline_rmse = float(
        tempo_results.loc[
            tempo_results["Model"]
            == "Mean baseline",
            "RMSE"
        ].iloc[0]
    )

    summary = {

        "source":
            "FMA official metadata/features archive",

        "audio_feature_rows":
            int(len(audio_features)),

        "audio_feature_count_mean_std":
            int(audio_features.shape[1]),

        "tempo_rows_used":
            int(len(X_tempo)),

        "genre_tempo_rows_before_class_filter":
            int(len(X_genre)),

        "genre_rows_used":
            int(len(genres_used)),

        "genre_classes_used":
            int(genres_used.nunique()),

        "tempo_target_note":
            (
                "FMA Echo Nest tempo is used "
                "as a proxy tempo label."
            ),

        "best_tempo_model":
            best_tempo_model,

        "best_tempo_rmse":
            float(
                tempo_results.iloc[0]["RMSE"]
            ),

        "baseline_tempo_rmse":
            baseline_rmse,

        **genre_changes,
    }

    with open(
        output_folder
        / "fma_extension_summary.json",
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

    tempo_plot = tempo_results.sort_values(
        "RMSE",
        ascending=False
    )

    plt.figure(figsize=(7.2, 4.4))

    plt.barh(
        tempo_plot["Model"],
        tempo_plot["RMSE"]
    )

    plt.xlabel(
        "5-fold OOF RMSE (BPM)"
    )

    plt.title(
        "FMA Tempo Prediction"
    )

    plt.tight_layout()

    plt.savefig(
        figure_folder
        / "fma_tempo_model_comparison.png",
        dpi=180
    )

    plt.close()

    # Actual vs predicted tempo
    rng = np.random.default_rng(
        RANDOM_STATE
    )

    plot_indices = rng.choice(
        len(y_tempo),
        size=min(4000, len(y_tempo)),
        replace=False
    )

    plt.figure(
        figsize=(5.4, 5.0)
    )

    plt.scatter(
        y_tempo.to_numpy()[
            plot_indices
        ],
        best_tempo_predictions[
            plot_indices
        ],
        s=9,
        alpha=0.25
    )

    low = min(
        float(y_tempo.min()),
        float(
            np.min(
                best_tempo_predictions
            )
        )
    )

    high = max(
        float(y_tempo.max()),
        float(
            np.max(
                best_tempo_predictions
            )
        )
    )

    plt.plot(
        [low, high],
        [low, high],
        "--",
        linewidth=1
    )

    plt.xlabel(
        "Tempo label (BPM)"
    )

    plt.ylabel(
        "OOF predicted BPM"
    )

    plt.title(
        "FMA Audio Features: Actual vs Predicted"
    )

    plt.tight_layout()

    plt.savefig(
        figure_folder
        / "fma_tempo_actual_vs_predicted.png",
        dpi=180
    )

    plt.close()

    # Genre comparison chart
    genre_plot = genre_results.set_index(
        "Model"
    )

    model_labels = [
        "Logistic\nRegression",
        "LightGBM"
    ]

    without_bpm = [
        genre_plot.loc[
            "Logistic Regression",
            "MacroF1"
        ],
        genre_plot.loc[
            "LightGBM",
            "MacroF1"
        ],
    ]

    with_bpm = [
        genre_plot.loc[
            "Logistic Regression + BPM",
            "MacroF1"
        ],
        genre_plot.loc[
            "LightGBM + BPM",
            "MacroF1"
        ],
    ]

    positions = np.arange(2)
    bar_width = 0.34

    plt.figure(
        figsize=(6.4, 4.3)
    )

    plt.bar(
        positions - bar_width / 2,
        without_bpm,
        bar_width,
        label="Audio features only"
    )

    plt.bar(
        positions + bar_width / 2,
        with_bpm,
        bar_width,
        label="Audio features + BPM"
    )

    plt.xticks(
        positions,
        model_labels
    )

    plt.ylabel(
        "5-fold OOF Macro F1"
    )

    plt.ylim(
        0,
        1
    )

    plt.title(
        "Does BPM Help Genre Classification?"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        figure_folder
        / "fma_genre_ablation.png",
        dpi=180
    )

    plt.close()

    # Number of tracks in each genre
    genre_counts = (
        genres_used
        .value_counts()
        .sort_values()
    )

    plt.figure(
        figsize=(7.2, 4.6)
    )

    plt.barh(
        genre_counts.index.astype(str),
        genre_counts.values
    )

    plt.xlabel(
        "Tracks"
    )

    plt.title(
        "FMA Genre Classes Used"
    )

    plt.tight_layout()

    plt.savefig(
        figure_folder
        / "fma_genre_counts.png",
        dpi=180
    )

    plt.close()

    # ---------------------------------------------------------------
    # Print results
    # ---------------------------------------------------------------

    print()
    print("=== FMA TEMPO RESULTS ===")
    print(
        tempo_results.to_string(
            index=False
        )
    )

    print()
    print("=== GENRE COMPARISON ===")
    print(
        genre_results.to_string(
            index=False
        )
    )

    print()
    print(
        "Summary saved to:",
        output_folder
        / "fma_extension_summary.json"
    )


if __name__ == "__main__":
    main()