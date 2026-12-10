from __future__ import annotations
from typing import Any
from numpy._typing._array_like import NDArray
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import os

def dedupe_with_counter(df: pd.DataFrame, column: str, sep: str = "_", start: int = 1) -> pd.DataFrame:
    """
    Append a counter to duplicate values in a string column.

    Parameters:
        df : pd.DataFrame
            The input DataFrame. It is not modified.
        column : str
            Name of the string column to make unique.
        sep : str, default "_"
            Separator placed between the original value and the counter.
        start : int, default 1
            Number given to the first duplicate (the second occurrence).

    Returns:
        pd.DataFrame
            A copy of `df` where duplicate values in `column` have a counter appended.

    Raises:
        KeyError
            If `column` is not in `df`.
    """
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found in DataFrame.")

    out = df.copy()
    s = out[column]

    # 0 for the first occurrence of each value, 1 for the second, and so on
    counts = s.groupby(s, dropna=True).cumcount()

    # Rename only the repeats, skipping missing values
    mask = s.notna() & (counts > 0)
    out.loc[mask, column] = (
        s[mask].astype(str) + sep + (counts[mask] - 1 + start).astype(int).astype(str)
    )
    return out


def clean_data(df: pd.DataFrame)->pd.DataFrame:
    """Drops na values, select only movies, and deduplicates titles.
    
    Parameters:
        df: pd.Dataframe
            Dataframe to clean and deduplicate
    
    """
    df = df.dropna(subset=["Runtime (mins)"])
    df = df.loc[df["Title Type"]=="movie"]
    df = dedupe_with_counter(df=df, column="Title")

    return df

def has_genre(genres, genre: str = "Action") -> int:
    """
    Check whether `genre` is one of the genres in a genre string.

    Parameters:
        genres : str or None
            A string listing genres, e.g. "['Action', 'Comedy']",
            '["Action", "Comedy"]', "Action, Comedy" or "Action|Comedy".
        genre : str, default "Action"
            The genre to look for. The match is exact and case-sensitive.

    Returns:
        int
            1 if `genre` is in the list, otherwise 0. Missing values
            (NaN/None) and empty lists return 0.

    """
    if pd.isna(genres):
        return 0
    # Remove the brackets, split on commas or pipes, and strip quotes and spaces
    tokens = [t.strip().strip("'\"").strip() for t in re.split(r"[,|]", str(genres).strip("[]"))]
    return int(genre in tokens)


def add_is_action(df: pd.DataFrame, col: str = "Genres", genre: str = "Action") -> pd.DataFrame:
    """
    Add an `is_action` column that is 1 if `genre` is one of the genres
    listed in `col`, and 0 otherwise.

    Parameters
        df : pd.DataFrame
            The input DataFrame. It is not modified.
        col : str, default "Genres"
            Name of the column holding the genre strings.
        genre : str, default "Action"
            The genre to look for, passed to `has_genre`.

    Returns
        pd.DataFrame
            A copy of `df` with a new integer column `is_action` (1 or 0).

    Raises
        KeyError
            If `col` is not in `df`.
    """
    if col not in df.columns:
        raise KeyError(f"Column '{col}' not found in DataFrame.")

    out = df.copy()
    out["is_action"] = out[col].apply(has_genre, genre=genre)
    return out

# def bootstrap(df: pd.DataFrame, n_samples: int, target_column: str, seed: int = 556) -> NDArray[np.float64]:
#     rng = np.random.default_rng(seed=seed)

#     bootstrap_means = np.empty(n_samples)

#     for i in range(n_samples):
#         sample_b = rng.choice(df[target_column], 
#                         size=len(df),
#                         replace=True)

#         bootstrap_means[i] = sample_b.mean()

#     return bootstrap_means

# def bootstrap_confidence_interval(bootstrap_values: NDArray[np.float64], quantiles: list[float]) -> tuple[Any, Any]:
#     #ratings_bootstrap_se = bootstrap_values.std(ddof=1)
#     lower, upper = np.round(np.quantile(bootstrap_values, quantiles), 4)

#     return (lower, upper)


def plot_boxplot_by_is_action(df: pd.DataFrame, response: str, col: str = "is_action",
                              labels: tuple = ("Not Action", "Action"),
                              jitter: float = 0.15, seed: int = 556):
    """
    Draw side-by-side boxplots of `response` for non-action (0) and
    action (1) observations, with every data point plotted on top.

    Parameters:
        df : pd.DataFrame
            The input data. It must contain `response` and `col`.
        response : str
            Name of the numeric response column (y-axis).
        col : str, default "is_action"
            Name of the 0/1 indicator column, e.g. made by `add_is_action`.
        labels : tuple of str, default ("Not Action", "Action")
            X-axis labels for the 0 group and the 1 group, in that order.
        jitter : float, default 0.15
            Largest horizontal offset for the points, so they don't stack on one line.
        seed : int, default 0
            Random seed for the jitter, so the plot looks the same every time.

    Returns
    -------
    matplotlib.axes.Axes
        The axes containing the plot.

    """

    data = [df.loc[df[col] == v, response].dropna().to_numpy() for v in (0, 1)]
    _, ax = plt.subplots(figsize=(5, 5))

    colors = ["#257de0", "#f47230"]  # blue, orange (colorblind-safe pair)
    positions = [1, 2]

    ax.boxplot(
        data, positions=positions, widths=0.5, showfliers=False, patch_artist=True,
        boxprops=dict(facecolor="none", edgecolor="#555555", linewidth=1.2),
        medianprops=dict(color="#222222", linewidth=2),
        whiskerprops=dict(color="#555555", linewidth=1.2),
        capprops=dict(color="#555555", linewidth=1.2),
    )

    # Jittered points on top
    rng = np.random.default_rng(seed)
    for pos, d, c in zip(positions, data, colors):
        x = pos + rng.uniform(-jitter, jitter, size=d.size)
        ax.scatter(x, d, s=28, color=c, alpha=0.7, edgecolor="white", linewidth=0.6, zorder=3)

    ax.set_xticks(positions)
    ax.set_xticklabels([f"{lab}\n(n={d.size})" for lab, d in zip(labels, data)])
    ax.set_xlabel("")
    ax.set_ylabel(response)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)

    save_path = os.path.join('..', 'figures', f'{response}_boxplot_by_isaction.png')

    plt.tight_layout()

    plt.savefig(save_path)

    plt.show()

def plot_action_count_by_year(df: pd.DataFrame, year_col: str = "Year",
                              col: str = "is_action"):
    """
    Plot the number of action observations (`is_action == 1`) in each year.

    Parameters:
        df : pd.DataFrame
            The input data. It must contain `year_col` and `col`.
        year_col : str, default "Year"
            Name of the integer year column (x-axis).
        col : str, default "is_action"
            Name of the 0/1 indicator column, e.g. made by `add_is_action`.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on. If None, a new figure and axes are created.

    Returns:
        matplotlib.axes.Axes
            The axes containing the plot.

    Raises:
        KeyError
            If `year_col` or `col` is not a column of `df`.

    Notes:
        Years between the first and last year that have no observations
        are plotted as 0, so the line doesn't skip over them.
    """
    for c in (year_col, col):
        if c not in df.columns:
            raise KeyError(f"Column '{c}' not found in DataFrame.")

    # Sum of a 0/1 column = number of action observations per year
    counts = df.groupby(year_col)[col].sum()
    counts = counts.reindex(range(counts.index.min(), counts.index.max() + 1), fill_value=0)

    _, ax = plt.subplots(figsize=(7, 4))

    ax.plot(counts.index, counts.values, color="#257de0", linewidth=2, marker="o", markersize=5)
    ax.set_xlabel(year_col)
    ax.set_ylabel("Number of action titles")
    ax.set_ylim(bottom=0)
    ax.xaxis.get_major_locator().set_params(integer=True)  # whole-number years only
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)

    plt.tight_layout()

    save_path = os.path.join('..', 'figures', f'action_count_by_year.png')
    plt.savefig(save_path)

    plt.show()

def plot_votes_hist_by_is_action(df: pd.DataFrame, response: str = "Num Votes", col: str = "is_action",
                                 labels: tuple = ("Not Action", "Action"), bins: int = 30,
                                 log_x: bool = True):
    """
    Plot overlapping histograms of `response` for non-action (0) and
    action (1) observations.

    Parameters:
        df : pd.DataFrame
            The input data. It must contain `response` and `col`.
        response : str, default "Num Votes"
            Name of the numeric column to plot (x-axis).
        col : str, default "is_action"
            Name of the 0/1 indicator column, e.g. made by `add_is_action`.
        labels : tuple of str, default ("Not Action", "Action")
            Legend labels for the 0 group and the 1 group, in that order.
        bins : int, default 30
            Number of bins. Both groups use the same bins.
        log_x : bool, default True
            If True, use log-spaced bins and a log x-axis. This suits skewed
            data like vote counts. Values of 0 or less are left out when True.

    Returns:
        matplotlib.axes.Axes
            The axes containing the plot.

    Raises:
        KeyError
            If `response` or `col` is not a column of `df`.
        ValueError
            If either group has no non-missing `response` values.

    """
    for c in (response, col):
        if c not in df.columns:
            raise KeyError(f"Column '{c}' not found in DataFrame.")

    data = [df.loc[df[col] == v, response].dropna().to_numpy() for v in (0, 1)]

    # Natural log of the values, so the x-axis shows ln(response)
    if log_x:
        data = [np.log(d[d > 0]) for d in data]

    # Shared bin edges so the two histograms line up
    all_vals = np.concatenate(data)
    edges = np.linspace(all_vals.min(), all_vals.max(), bins + 1)

    _, ax = plt.subplots(figsize=(7, 4))

    colors = ["#257de0", "#f47230"]  # blue, orange
    for d, lab, c in zip(data, labels, colors):
        ax.hist(d, bins=edges, color=c, alpha=0.55, edgecolor="white", linewidth=0.8,
                label=f"{lab} (n={d.size})")

        mean = d.mean()
        mean_text = f"{mean:.2f}" if log_x else f"{mean:,.0f}"
        ax.axvline(mean, color=c, linestyle="--", linewidth=2, label=f"{lab} mean = {mean_text}")

    ax.set_xlabel(response + (" (ln)" if log_x else ""))
    ax.set_ylabel("Number of titles")
    ax.yaxis.get_major_locator().set_params(integer=True)  # whole-number counts only
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)

    plt.tight_layout()

    save_path = os.path.join('..', 'figures', f'num_votes_by_isaction_hist.png')
    plt.savefig(save_path)

    plt.show()

def plot_rating_vs_votes(df: pd.DataFrame, x: str = "Num Votes", y: str = "IMDb Rating",
                         col: str = "is_action", labels: tuple = ("Not Action", "Action"),
                         log_x: bool = True):
    """
    Scatter plot of `y` against `x`, with points colored by the 0/1 column `col`.

    Parameters:
        df : pd.DataFrame
            The input data. It must contain `x`, `y` and `col`.
        x : str, default "Num Votes"
            Name of the column for the x-axis.
        y : str, default "IMDb Rating"
            Name of the column for the y-axis.
        col : str, default "is_action"
            Name of the 0/1 indicator column used for color, e.g. made by `add_is_action`.
        labels : tuple of str, default ("Not Action", "Action")
            Legend labels for the 0 group and the 1 group, in that order.
        log_x : bool, default True
            If True, use a log x-axis, which suits skewed data like vote counts.
            Rows where `x` is 0 or less are left out when True.

    Returns:
        matplotlib.axes.Axes
            The axes containing the plot.

    Raises:
        KeyError
            If `x`, `y` or `col` is not a column of `df`.
    """
    for c in (x, y, col):
        if c not in df.columns:
            raise KeyError(f"Column '{c}' not found in DataFrame.")

    _, ax = plt.subplots(figsize=(7, 5))

    colors = ["#257de0", "#f47230"]  # blue, orange (colorblind-safe pair)
    for v, lab, c in zip((0, 1), labels, colors):
        sub = df.loc[df[col] == v, [x, y]].dropna()
        if log_x:
            sub = sub[sub[x] > 0]
        x_vals = np.log(sub[x]) if log_x else sub[x]  # natural log
        ax.scatter(x_vals, sub[y], s=30, color=c, alpha=0.6, edgecolor="white", linewidth=0.6,
                label=f"{lab} (n={len(sub)})")

    ax.set_xlabel(x + (" (ln)" if log_x else ""))
    ax.set_ylabel(y)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)

    plt.tight_layout()
    save_path = os.path.join('..', 'figures', f'rating_vs_votes_by_isaction.png')

    plt.savefig(save_path)
    plt.show()
