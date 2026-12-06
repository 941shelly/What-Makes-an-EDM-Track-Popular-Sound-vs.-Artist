"""Clean the raw data into two analysis tables.

edm_tracks.csv        one row per EDM track (the modeling sample)
reference_tracks.csv  one row per non-EDM track, used only to measure an
                      artist's track record outside EDM

Cleaning rules (each step is logged so the README numbers can be checked):
1. A track listed in several playlists appears several times. Keep one row
   per Spotify track id (the first playlist's subgenre).
2. The same song sometimes exists under several track ids (single vs. album
   release). Keep the most popular version of each title + artist.
3. Drop tracks with popularity 0. On Spotify these are mostly superseded
   or relinked versions rather than songs nobody plays.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "spotify_songs.csv"
OUT = ROOT / "data" / "processed"

AUDIO = [
    "danceability", "energy", "key", "loudness", "mode", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
    "duration_min",
]


def dedupe(df: pd.DataFrame, label: str) -> pd.DataFrame:
    n0 = len(df)
    df = df.drop_duplicates("track_id")
    n1 = len(df)
    df = (df.sort_values("track_popularity", ascending=False)
            .drop_duplicates(["track_name", "track_artist"]))
    n2 = len(df)
    df = df[df["track_popularity"] > 0]
    n3 = len(df)
    print(f"[{label}] rows {n0:,} -> unique ids {n1:,} -> unique songs {n2:,} "
          f"-> popularity > 0 {n3:,}")
    return df


def main() -> None:
    raw = pd.read_csv(RAW)
    raw = raw.dropna(subset=["track_artist", "track_name"])
    raw["duration_min"] = raw["duration_ms"] / 60_000
    raw["release_year"] = pd.to_numeric(
        raw["track_album_release_date"].astype(str).str[:4], errors="coerce")

    edm = dedupe(raw[raw["playlist_genre"] == "edm"].copy(), "EDM")
    edm = edm.rename(columns={"playlist_subgenre": "subgenre"})

    other = raw[(raw["playlist_genre"] != "edm")
                & (~raw["track_id"].isin(raw.loc[raw["playlist_genre"] == "edm", "track_id"]))]
    other = dedupe(other.copy(), "reference (non-EDM)")

    keep = ["track_id", "track_name", "track_artist", "track_popularity",
            "subgenre", "release_year"] + AUDIO
    OUT.mkdir(parents=True, exist_ok=True)
    edm[keep].to_csv(OUT / "edm_tracks.csv", index=False)
    other[["track_id", "track_artist", "track_popularity"]].to_csv(
        OUT / "reference_tracks.csv", index=False)
    print(f"Saved {len(edm):,} EDM tracks by {edm['track_artist'].nunique():,} artists")


if __name__ == "__main__":
    main()
