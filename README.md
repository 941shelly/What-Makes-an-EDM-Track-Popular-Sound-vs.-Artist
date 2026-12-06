# What Makes an EDM Track Popular? Sound vs. Artist

**Can you predict an EDM track's Spotify popularity from how it sounds, or does it depend on who made it?**

Using 4,728 EDM tracks, I find that the artist's track record predicts popularity better than 11 audio features combined (out-of-sample R² **0.25 vs. 0.16**). Together they explain about **36%** of the variation.

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

---

## Why I built this

I run [9owls Rhythm](#), a DJ booking and artist-incubation platform between New York and Shanghai. Promoters, labels and artists constantly argue about what makes a track take off: the drop, the vocal, the tempo, or the name on the release.

This project tests that question with public data. It is also a warm-up for my main research question, the **"imported talent premium"**: whether Shanghai audiences reward international DJs beyond what their following explains. Both projects ask whether **reputation** or **product** drives demand.

---

## Key findings

### 1. Who made the track predicts popularity better than how it sounds

![Model comparison](figures/02_what_predicts_popularity.png)

| Features | Best model | Out-of-sample R² | Mean abs. error (points) |
| --- | --- | --- | --- |
| None (predict the average) | — | 0.00 | 15.9 |
| Sound: 11 audio features + subgenre | Gradient boosting | 0.16 | 14.6 |
| Artist track record (3 features) | Linear (ridge) | 0.25 | 13.4 |
| Artist track record + release year | Gradient boosting | 0.27 | 13.1 |
| All features | Gradient boosting | **0.36** | **12.3** |

R² and errors are averaged over five cross-validation folds. Popularity runs from 0 to 100.

Three facts about the artist (the average popularity of their *other* songs, how many they have, and whether this is their first) beat 11 measures of the music itself. In the full model, shuffling the artist's track record drops R² by **0.23**. Shuffling any single audio feature drops it by **0.03 or less**.

### 2. Pop EDM, the most popular subgenre, is the least club-shaped

![Subgenre profiles](figures/01_subgenre_profiles.png)

Club subgenres sit on the dance-floor grid: two-thirds to three-quarters of big room, electro house and progressive tracks fall between 120 and 130 BPM. Pop EDM does not. Only **33%** of its tracks are in that range, but **92%** have vocals, and it has the highest median popularity (**48** vs. 32-39). For streaming, being playable on the radio counts for more than being playable in a DJ set.

### 3. Within subgenres, vocals and loudness help; length and intensity hurt

![Audio effects](figures/03_sound_effects.png)

A linear model holds the subgenre and every other feature fixed. One standard deviation more instrumentalness (fewer vocals) is linked to **2.2 points** less popularity. Longer tracks lose **1.2 points**. Louder masters gain **2.8**. Energy and loudness are correlated (r = 0.64), so read those two together: *at the same loudness*, more intense tracks score lower.

---

## Data

| | |
| --- | --- |
| **Source** | [TidyTuesday, 21 Jan 2020](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-01-21): about 33,000 songs from Spotify playlists, collected by Kaylin Pavlik with the [`spotifyr`](https://www.rcharlie.com/spotifyr/) package |
| **Outcome** | Spotify `track_popularity` (0-100), a snapshot taken when the data were collected |
| **Features** | Spotify audio features, playlist subgenre, release year |
| **Sample** | 4,728 EDM tracks by 2,292 artists in four subgenres: big room, electro house, pop EDM, progressive electro house |
| **Reference set** | 19,428 non-EDM tracks, used **only** to measure an artist's track record outside EDM |

**Cleaning** (`src/clean.py`):

| Step | Rows |
| --- | --- |
| EDM playlist entries | 6,043 |
| One row per Spotify track ID (tracks appear in several playlists) | 5,537 |
| One row per song (keep the most popular of the single and album versions) | 5,335 |
| Drop popularity = 0 (mostly superseded or relinked versions) | **4,728** |

---

## Method

**Artist track record without leakage.** For each track, the feature is the mean popularity of the artist's *other* songs. It is rebuilt inside every cross-validation fold from training tracks and non-EDM tracks only. No test track's popularity can reach a feature. About 73% of tracks have an artist with at least one other song. The rest get the overall mean plus a "first track" flag.

**Models.** Ridge regression (standardized features, penalty chosen by internal CV) and histogram gradient boosting (scikit-learn), each run on the same five folds.

**Importance.** Permutation importance on each held-out fold for the full gradient boosting model, averaged across folds (`results/permutation_importance.csv`).

**Effects.** Standardized ridge coefficients from the sound-only model fit on all tracks (`results/audio_effects.csv`). They describe associations, not causes.

Musical key is left out because it is a category with no natural order (coding B as "more than" C is meaningless).

---

## Limitations

- **This is not causal.** Popular artists get better producers, budgets and playlist slots. Their track record captures all of that, not reputation alone.
- **Playlist sample.** Tracks come from curated playlists, not a random draw from Spotify, so obscure releases are under-represented.
- **Snapshot outcome.** Popularity was measured once, around January 2020, and favors recent and recently promoted tracks. Release year matters in the model for this reason.
- **Subgenre labels belong to playlists, not tracks.** A track's subgenre is the playlist it was found on.
- **Popularity is unexplained for the most part.** Even the best model leaves about 64% of the variation unexplained. Marketing, timing and playlist placement are not in the data.

---

## Repository structure

```
edm-hit-analysis/
├── src/
│   ├── get_data.py     # download the raw CSV
│   ├── clean.py        # dedupe, filter, build EDM + reference tables
│   ├── model.py        # cross-validated models, importance, effects
│   └── figures.py      # the three README figures
├── results/            # CSV outputs behind every number in this README
├── figures/            # PNG charts
├── run_all.sh          # reproduce everything
├── requirements.txt
└── LICENSE
```

## Reproduce

```bash
git clone https://github.com/<your-username>/edm-hit-analysis.git
cd edm-hit-analysis
pip install -r requirements.txt
./run_all.sh          # about 30 seconds
```

---

## Next steps

- **Add the artist's following.** Spotify follower counts would separate "famous artist" from "artist whose past songs were popular."
- **Hit classification.** Predict the top 10% of tracks rather than the 0-100 score, which is closer to how labels actually decide.
- **Bring it to Shanghai.** Apply the same split between reputation and sound to live demand, using Resident Advisor event data for my imported talent premium research.

---

## Author

**Siyi Zhou** · M.A. candidate, Quantitative Methods in the Social Sciences (Data Science), Columbia University · Founder, 9owls Rhythm
[LinkedIn](https://www.linkedin.com/in/your-handle)
