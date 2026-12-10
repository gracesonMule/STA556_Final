# IMDb Ratings: Action vs. Non-Action Movies

## Scope

This project tests whether a movie's number of votes predicts its IMDb rating, and whether that relationship differs for action movies. The data is an IMDb ratings export (`ratings.csv`), cleaned to 479 movies (93 action, 386 non-action). An ANCOVA model with an interaction term predicts `IMDb Rating` from ln(`Num Votes`) and `is_action`. The coefficients (bootstrap means), standard errors and 95% intervals come from 2,000 bootstrap resamples (seed 556).

## Main finding

Ratings rise with ln(`Num Votes`) in both groups, about 2.8 times faster for action movies: the slope is 0.23 for non-action movies (95% CI 0.19 to 0.27) and 0.41 higher for action movies (95% CI 0.22 to 0.64). The fitted lines cross at about 440,000 votes, so action movies are predicted to rate lower than non-action movies with the same number of votes below that point and higher above it. These are associations in one person's rating history, not causal effects.

## How to run

1. Install Python 3.12+, [Quarto](https://quarto.org/docs/get-started/), and the packages: `pip install -r requirements.txt`

2. From the project root, render the report, which creates `reports/analysis.html`:

```bash
quarto render reports/analysis.qmd
```

Code: `src/ancova.py` (model), `src/util_functions.py` (cleaning and plots), `EDA.ipynb` (exploration).

## Data dictionary

| Variable | Type | Description |
|---|---|---|
| `Const` | string | IMDb title ID (starts with `tt`). Primary key. |
| `Your Rating` | integer | Rating (1–10) from the list's owner. Not used. |
| `Date Rated` | date | Date the list's owner rated the title. |
| `Title` | string | Title name. Duplicates get a suffix such as `_1`. |
| `URL` | string | Link to the title's IMDb page. |
| `Title Type` | categorical | Kind of title. Only `movie` is kept. |
| `IMDb Rating` | float | IMDb's weighted user rating (1–10). Model response. |
| `Runtime (mins)` | integer | Running time in minutes. Rows missing it are dropped. |
| `Year` | integer | Release year. |
| `Genres` | string | IMDb genres, separated by commas. |
| `Num Votes` | integer | Number of IMDb user ratings at export time. |
| `Release Date` | date | Date of first release. |
| `Directors` | string | Director names, separated by commas. |
| `is_action` | integer | Derived: 1 if `Genres` includes Action, else 0. Model group. |
| `log_votes` | float | Derived: natural log of `Num Votes`. Model covariate. |
