"""Make the three README figures from the cleaned data and model results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"
FIG = ROOT / "figures"

BLUE, RED, ORANGE = "#257de0", "#ec4647", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": TEXT2, "ytick.color": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False,
    "figure.facecolor": "white", "savefig.dpi": 200, "savefig.bbox": "tight",
})



LABEL = {"big room": "Big room", "progressive electro house": "Progressive electro house",
         "electro house": "Electro house", "pop edm": "Pop EDM"}


def fig_subgenres(edm: pd.DataFrame) -> None:
    """Two small multiples on one shared y axis: club tempo share, vocal share."""
    g = edm.groupby("subgenre")
    stats = pd.DataFrame({
        "club_tempo": g["tempo"].apply(lambda s: s.between(120, 130).mean()),
        "vocal": g["instrumentalness"].apply(lambda s: (s < 0.1).mean()),
        "popularity": g["track_popularity"].median(),
    }).sort_values("popularity")
    labels = [f"{LABEL[i]}\n(median popularity {p:.0f})"
              for i, p in stats["popularity"].items()]
    y = np.arange(len(stats))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    panels = [("club_tempo", "Tracks at 120-130 BPM"), ("vocal", "Tracks with vocals")]
    for ax, (col, title) in zip(axes, panels):
        ax.barh(y, stats[col], height=0.5, color=BLUE)
        for yi, v in zip(y, stats[col]):
            ax.text(v + 0.02, yi, f"{v:.0%}", va="center", fontsize=10, color=TEXT)
        ax.set_xlim(0, 1.12)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.xaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=11, fontweight="normal", color=TEXT)
    axes[0].set_yticks(y, labels)
    fig.suptitle("Pop EDM, the most popular subgenre, is the least club-shaped",
                 x=0.02, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.02, -0.04, "Vocals = Spotify instrumentalness below 0.1. "
             "Subgenres sorted by median popularity (0-100).", fontsize=9, color=TEXT2)
    fig.tight_layout()
    fig.savefig(FIG / "01_subgenre_profiles.png")
    plt.close(fig)


def fig_models(comp: pd.DataFrame) -> None:
    order = ["Sound", "Artist track record", "Artist + release year", "All features"]
    labels = ["Sound\n(11 audio features + subgenre)", "Artist track record\n(3 features)",
              "Artist + release year", "All features"]
    models = [("Gradient boosting", BLUE), ("Linear (ridge)", ORANGE)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(order))[::-1].astype(float)
    h = 0.34
    for j, (name, color) in enumerate(models):
        m = comp[comp.model == name].set_index("features").loc[order]
        yy = y + (h / 2 + 0.02) * (1 if j == 0 else -1)
        ax.barh(yy, m["r2_mean"], height=h, color=color, label=name,
                xerr=m["r2_sd"], error_kw=dict(ecolor=TEXT2, capsize=2, linewidth=0.8))
        for yi, v, sdv in zip(yy, m["r2_mean"], m["r2_sd"]):
            ax.text(v + sdv + 0.008, yi, f"{v:.2f}", va="center", fontsize=9.5, color=TEXT)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 0.42)
    ax.set_xlabel("Variance in Spotify popularity explained (out-of-sample R\u00b2, mean of 5 folds \u00b1 1 SD)")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    ax.set_title("Who made the track predicts popularity better than how it sounds")
    fig.savefig(FIG / "02_what_predicts_popularity.png")
    plt.close(fig)


def fig_effects(effects: pd.Series) -> None:
    pretty = {
        "danceability": "Danceability", "energy": "Energy", "loudness": "Loudness", "mode": "Major key", "speechiness": "Speechiness",
        "acousticness": "Acousticness", "instrumentalness": "Instrumentalness (no vocals)",
        "liveness": "Liveness", "valence": "Valence (musical positivity)",
        "tempo": "Tempo", "duration_min": "Track length",
    }
    eff = effects[effects.index.isin(pretty)].sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    colors = [RED if v < 0 else BLUE for v in eff]
    ax.barh(range(len(eff)), eff.values, height=0.55, color=colors)
    for i, v in enumerate(eff.values):
        ax.text(v + (0.12 if v >= 0 else -0.12), i, f"{v:+.1f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=10, color=TEXT)
    ax.set_yticks(range(len(eff)), [pretty[i] for i in eff.index])
    ax.axvline(0, color=TEXT2, linewidth=1)
    lim = np.abs(eff).max() + 1
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Change in popularity (points, 0-100 scale) per 1 SD increase,\n"
                  "holding other features and subgenre fixed")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Vocal, loud, upbeat tracks score higher; long, high-energy ones lower")
    fig.savefig(FIG / "03_sound_effects.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    edm = pd.read_csv(DATA / "edm_tracks.csv")
    comp = pd.read_csv(RES / "model_comparison.csv")
    effects = pd.read_csv(RES / "audio_effects.csv", index_col=0).iloc[:, 0]
    fig_subgenres(edm)
    fig_models(comp)
    fig_effects(effects)
    print(f"Saved figures to {FIG}")


if __name__ == "__main__":
    main()
