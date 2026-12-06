"""Does the sound of an EDM track predict its popularity, or does the artist?

Compares cross-validated models that predict Spotify popularity (0-100) from
different feature sets:

    Sound                  11 audio features + subgenre
    Artist track record    mean popularity of the artist's *other* tracks,
                           how many there are, and a first-track flag
    Artist + release year  the above + year of release
    All features           everything

Artist track record is built inside each fold from training tracks and
non-EDM tracks only, so no test-set popularity ever leaks into a feature.

Outputs (results/):
    model_comparison.csv      R^2 and MAE per model and feature set
    permutation_importance.csv  which features the best model relies on
    audio_effects.csv         direction of each audio feature (linear model)
    subgenre_profile.csv      median sound of each subgenre
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"
SEED = 42
N_SPLITS = 5

# Musical key (0-11) is left out: it is a category with no order, and as a
# number it would imply that B is "more" than C.
AUDIO = [
    "danceability", "energy", "loudness", "mode", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
    "duration_min",
]
ARTIST = ["artist_track_record", "artist_n_other_tracks", "artist_is_new"]
FEATURE_SETS = {
    "Sound": AUDIO + ["subgenre"],
    "Artist track record": ARTIST,
    "Artist + release year": ARTIST + ["release_year"],
    "All features": AUDIO + ["subgenre"] + ARTIST + ["release_year"],
}


def add_artist_record(train: pd.DataFrame, test: pd.DataFrame,
                      reference: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean popularity of each artist's OTHER tracks, from data the model may see.

    Pool = training EDM tracks + all non-EDM tracks. A training track excludes
    itself (leave-one-out); a test track is never in the pool to begin with.
    Artists with no other track get the pool mean and artist_is_new = 1.
    """
    pool = pd.concat([train[["track_artist", "track_popularity"]],
                      reference[["track_artist", "track_popularity"]]])
    stats = pool.groupby("track_artist")["track_popularity"].agg(["sum", "count"])
    prior = pool["track_popularity"].mean()

    def build(df: pd.DataFrame, in_pool: bool) -> pd.DataFrame:
        df = df.copy()
        s = df["track_artist"].map(stats["sum"]).fillna(0)
        n = df["track_artist"].map(stats["count"]).fillna(0)
        if in_pool:
            s, n = s - df["track_popularity"], n - 1
        df["artist_n_other_tracks"] = n
        df["artist_is_new"] = (n == 0).astype(int)
        df["artist_track_record"] = np.where(n > 0, s / n.where(n > 0, 1), prior)
        return df

    return build(train, True), build(test, False)


def make_model(kind: str, features: list[str]):
    cat = [f for f in features if f == "subgenre"]
    num = [f for f in features if f != "subgenre"]
    if kind == "Linear (ridge)":
        pre = ColumnTransformer([("num", StandardScaler(), num),
                                 ("cat", OneHotEncoder(drop="first"), cat)])
        return make_pipeline(pre, RidgeCV(alphas=np.logspace(-2, 3, 20)))
    pre = ColumnTransformer([("num", "passthrough", num),
                             ("cat", OneHotEncoder(), cat)])
    return make_pipeline(pre, HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=30, random_state=SEED))


def main() -> None:
    edm = pd.read_csv(DATA / "edm_tracks.csv").reset_index(drop=True)
    reference = pd.read_csv(DATA / "reference_tracks.csv")
    y = edm["track_popularity"]
    RES.mkdir(exist_ok=True)

    folds = list(KFold(N_SPLITS, shuffle=True, random_state=SEED).split(edm))
    rows, importances = [], []
    for k, (tr, te) in enumerate(folds):
        train, test = add_artist_record(edm.iloc[tr], edm.iloc[te], reference)
        rows.append({"model": "Baseline (mean)", "features": "None", "fold": k,
                     "r2": r2_score(y.iloc[te], np.full(len(te), y.iloc[tr].mean())),
                     "mae": mean_absolute_error(y.iloc[te], np.full(len(te), y.iloc[tr].mean()))})
        for kind in ["Linear (ridge)", "Gradient boosting"]:
            for name, feats in FEATURE_SETS.items():
                m = make_model(kind, feats).fit(train[feats], y.iloc[tr])
                pred = m.predict(test[feats])
                rows.append({"model": kind, "features": name, "fold": k,
                             "r2": r2_score(y.iloc[te], pred),
                             "mae": mean_absolute_error(y.iloc[te], pred)})
                if kind == "Gradient boosting" and name == "All features":
                    pi = permutation_importance(m, test[feats], y.iloc[te],
                                                n_repeats=10, random_state=SEED,
                                                scoring="r2")
                    importances.append(pd.Series(pi.importances_mean, index=feats))
        print(f"fold {k + 1}/{N_SPLITS} done")

    res = pd.DataFrame(rows)
    summary = (res.groupby(["model", "features"])
                  .agg(r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
                       mae_mean=("mae", "mean"))
                  .reset_index().sort_values("r2_mean"))
    summary.to_csv(RES / "model_comparison.csv", index=False)
    print(summary.round(3).to_string(index=False))

    imp = (pd.concat(importances, axis=1).agg(["mean", "std"], axis=1)
             .rename(columns={"mean": "r2_drop_mean", "std": "r2_drop_sd"})
             .sort_values("r2_drop_mean", ascending=False))
    imp.index.name = "feature"
    imp.to_csv(RES / "permutation_importance.csv")
    print(imp.round(4).to_string())

    # Direction of each audio effect: standardized ridge on sound only, all data.
    lin = make_model("Linear (ridge)", AUDIO + ["subgenre"]).fit(
        edm[AUDIO + ["subgenre"]], y)
    names = lin[0].get_feature_names_out()
    coefs = pd.Series(lin[-1].coef_, index=[n.split("__")[1] for n in names])
    coefs.rename("points_per_sd").sort_values().to_csv(RES / "audio_effects.csv")
    print(coefs.sort_values().round(2).to_string())

    profile = edm.groupby("subgenre")[
        ["tempo", "energy", "danceability", "valence", "instrumentalness",
         "loudness", "duration_min", "track_popularity"]].median()
    profile["n_tracks"] = edm["subgenre"].value_counts()
    profile.to_csv(RES / "subgenre_profile.csv")
    print(profile.round(3).to_string())


if __name__ == "__main__":
    main()
