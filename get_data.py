"""Download the raw Spotify songs dataset (TidyTuesday, 2020-01-21).

The data were collected by Kaylin Pavlik with the `spotifyr` R package and
published through the TidyTuesday project. About 33,000 songs from six
genres, with Spotify audio features and a popularity score.
"""
from pathlib import Path
from urllib.request import urlretrieve

URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/"
    "data/2020/2020-01-21/spotify_songs.csv"
)
RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "spotify_songs.csv"


def main() -> None:
    RAW.parent.mkdir(parents=True, exist_ok=True)
    if RAW.exists():
        print(f"Already downloaded: {RAW}")
        return
    print(f"Downloading {URL}")
    urlretrieve(URL, RAW)
    print(f"Saved to {RAW}")


if __name__ == "__main__":
    main()
