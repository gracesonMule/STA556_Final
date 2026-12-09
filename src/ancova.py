import numpy as np
import pandas as pd
from numpy.typing import NDArray
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.legend_handler import HandlerTuple
import os


def ols_svd(X, y):
    """Least-squares coefficients for y ≈ X @ beta, computed with numpy's SVD."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    
    return Vt.T @ ((U.T @ y) / s)


def fit_ancova(y, x, g, interaction: bool = True):
    """
    Fit an ANCOVA model by least squares (via SVD), with the same coding and
    coefficient order as R's lm().

    With interaction=True (R: lm(y ~ g * x)):
        y = b0 + b1*g + b2*x + b3*(g*x) + error
    With interaction=False (R: lm(y ~ g + x)):
        y = b0 + b1*g + b2*x + error

    g is a 0/1 group indicator, and group 0 is the reference (baseline) group:
        b0 : group 0's predicted y at x = 0                                (R: "(Intercept)")
        b1 : offset, group 1 minus group 0 at x = 0                        (R: "g")
        b2 : slope of x in group 0 (the shared slope if interaction=False)  (R: "x")
        b3 : group 1's slope minus group 0's slope, so group 1's slope
             is b2 + b3                                                     (R: "g:x")
    Without the interaction the lines are parallel, so b1 is the same gap at every x.

    Parameters
    ----------
    y, x, g : array-like
        Response, covariate, and 0/1 group indicator (same length, no missing values).
    interaction : bool, default True
        If True, include the g*x interaction term, so each group gets its own slope.

    Returns
    -------
    dict
        "coef": array [b0, b1, b2, b3] (or [b0, b1, b2] if interaction=False),
        "fitted": fitted values, "residuals": y - fitted.

    Raises
    ------
    ValueError
        If there are missing values, g isn't coded 0/1, or the model can't be
        fit (see `ols_svd`).
    """
    y, x, g = (np.asarray(a, dtype=float) for a in (y, x, g))
    if np.isnan(y).any() or np.isnan(x).any() or np.isnan(g).any():
        raise ValueError("Inputs contain missing values; drop those rows first.")
    if not np.isin(g, [0, 1]).all():
        raise ValueError("g must contain only 0 and 1 (0 = reference group).")

    # Same column order as R's lm(y ~ g * x): (Intercept), g, x, g:x
    columns = [np.ones_like(x), g, x]
    if interaction:
        columns.append(g * x)
    X = np.column_stack(columns)

    coef = ols_svd(X, y)
    fitted = X @ coef
    return {"coef": coef, "fitted": fitted, "residuals": y - fitted}


def bootstrap_ancova_coefs(df: pd.DataFrame, n_samples: int, y_col: str, x_col: str, g_col: str,
                           seed: int = 556, interaction: bool = True) -> NDArray[np.float64]:
    """
    Bootstrap the coefficients of the ANCOVA model fit by `fit_ancova`.

    Each bootstrap sample draws len(df) rows with replacement, keeping each
    row's y, x and g together. It then refits the model and stores the coefficients.

    Parameters
    ----------
    df : pd.DataFrame
        Data containing the three model columns, with no missing values
        (drop those rows first).
    n_samples : int
        Number of bootstrap samples.
    y_col : str
        Name of the response column.
    x_col : str
        Name of the covariate column.
    g_col : str
        Name of the 0/1 group indicator column (0 = reference group).
    seed : int, default 556
        Seed for the random number generator, so results are reproducible.
    interaction : bool, default True
        Passed to `fit_ancova`. If True, the model includes the g*x interaction.

    Returns
    -------
    NDArray[np.float64]
        Array of shape (n_samples, 4) with rows [b0, b1, b2, b3], or
        (n_samples, 3) with rows [b0, b1, b2] if interaction=False.

    Raises
    ------
    KeyError
        If any of the three columns is not in `df`.
    ValueError
        If the model can't be fit to the full data (see `fit_ancova`).
    """
    for c in (y_col, x_col, g_col):
        if c not in df.columns:
            raise KeyError(f"Column '{c}' not found in DataFrame.")

    y, x, g = (df[c].to_numpy(dtype=float) for c in (y_col, x_col, g_col))
    n = len(df)

    n_coef = len(fit_ancova(y, x, g, interaction)["coef"])

    rng = np.random.default_rng(seed=seed)
    bootstrap_coefs = np.empty((n_samples, n_coef))

    for i in range(n_samples):
        # Resample whole rows so each y stays paired with its x and g
        idx = rng.choice(n, size=n, replace=True)
        
        bootstrap_coefs[i] = fit_ancova(y[idx], x[idx], g[idx], interaction)["coef"]

    return bootstrap_coefs


def summarize_bootstrap(coef, bootstrap_coefs: NDArray[np.float64],
                        names=None, level: float = 0.95) -> pd.DataFrame:
    """
    Report each coefficient's estimate, bootstrap standard error and
    percentile confidence interval.

    Parameters
    ----------
    coef : array-like
        Coefficients from the fit on the full data, e.g. fit_ancova(...)["coef"].
    bootstrap_coefs : NDArray[np.float64]
        Output of `bootstrap_ancova_coefs`.
    names : list of str, optional
        Row labels, in the same order as `coef`. Defaults to "b0", "b1", ...
    level : float, default 0.95
        Confidence level for the percentile interval.

    Returns
    -------
    pd.DataFrame
        One row per coefficient with these columns:
        "estimate" (the full-data estimate), "boot_se" (the bootstrap standard
        error), and "ci_lower" and "ci_upper" (the percentile interval bounds).
    """
    coef = np.asarray(coef, dtype=float)
    if names is None:
        names = [f"b{i}" for i in range(len(coef))]
    alpha = (1 - level) / 2
    lower, upper = np.percentile(bootstrap_coefs, [100 * alpha, 100 * (1 - alpha)], axis=0)
    return pd.DataFrame(
        {
            "estimate": coef,
            "boot_se": bootstrap_coefs.std(axis=0, ddof=1),
            "ci_lower": lower,
            "ci_upper": upper,
        },
        index=list(names),
    )


def plot_ancova_fit(df: pd.DataFrame, coef, bootstrap_coefs: NDArray[np.float64],
                    y_col: str, x_col: str, g_col: str, x_label: str,
                    labels: tuple = ("Not Action", "Action"), level: float = 0.95):
    """
    Plot the data with each group's fitted ANCOVA line and a bootstrap
    confidence band around it.

    Parameters
    ----------
    df : pd.DataFrame
        The data the model was fit to. It must contain `y_col`, `x_col` and `g_col`.
    coef : array-like
        Coefficients from the full-data fit, e.g. fit_ancova(...)["coef"].
        Four values [b0, b1, b2, b3] mean the model has the interaction term.
        Three values [b0, b1, b2] mean it doesn't.
    bootstrap_coefs : NDArray[np.float64]
        Output of `bootstrap_ancova_coefs` for the same model and columns,
        with shape (n_samples, len(coef)).
    y_col : str
        Name of the response column (y-axis).
    x_col : str
        Name of the covariate column (x-axis).
    g_col : str
        Name of the 0/1 group indicator column.
    x_label: str
        Label to use for x-axis
    labels : tuple of str, default ("Not Action", "Action")
        Legend labels for group 0 and group 1, in that order.
    level : float, default 0.95
        Confidence level for the band.

    Returns
    -------
    matplotlib.axes.Axes
        The axes containing the plot.

    Raises
    ------
    KeyError
        If `y_col`, `x_col` or `g_col` is not a column of `df`.
    ValueError
        If `coef` doesn't have 3 or 4 values, or `bootstrap_coefs` doesn't
        have one column per coefficient.
    """
    for c in (y_col, x_col, g_col):
        if c not in df.columns:
            raise KeyError(f"Column '{c}' not found in DataFrame.")
    coef = np.asarray(coef, dtype=float)
    bootstrap_coefs = np.asarray(bootstrap_coefs, dtype=float)
    if coef.size not in (3, 4):
        raise ValueError("`coef` must have 3 values (no interaction) or 4 values (with interaction).")
    if bootstrap_coefs.ndim != 2 or bootstrap_coefs.shape[1] != coef.size:
        raise ValueError("`bootstrap_coefs` must have one column per coefficient in `coef`.")
    interaction = coef.size == 4

    data = df[[y_col, x_col, g_col]].dropna()
    
    _, ax = plt.subplots(figsize=(7, 5))

    colors = ["#257de0", "#f47230"]  # blue, orange
    alpha = (1 - level) / 2
    handles, names = [], []

    for v, lab, c in zip((0, 1), labels, colors):
        sub = data[data[g_col] == v]
        if sub.empty:
            continue

        ax.scatter(sub[x_col], sub[y_col], s=22, color=c, alpha=0.4, edgecolor="none", zorder=1)

        # Design matrix along a grid of x values, in the same column order as fit_ancova
        grid = np.linspace(sub[x_col].min(), sub[x_col].max(), 200)
        columns = [np.ones_like(grid), np.full_like(grid, v), grid]
        if interaction:
            columns.append(v * grid)
        G = np.column_stack(columns)

        fitted = G @ coef                     # line from the full-data fit
        boot_lines = bootstrap_coefs @ G.T    # one line per bootstrap sample
        lower, upper = np.percentile(boot_lines, [100 * alpha, 100 * (1 - alpha)], axis=0)

        band = ax.fill_between(grid, lower, upper, color=c, alpha=0.25, linewidth=0, zorder=2)
        line, = ax.plot(grid, fitted, color=c, linewidth=2.5, zorder=3,
                        path_effects=[pe.Stroke(linewidth=4.5, foreground="white"), pe.Normal()])
        handles.append((band, line))
        names.append(f"{lab} (n={len(sub)})")

    # One legend entry per group, showing the line drawn over its band
    ax.legend(handles, names, handler_map={tuple: HandlerTuple(ndivide=None)},
              title=f"Fitted line and {level:.0%} bootstrap CI", alignment="left",
              frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_col)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)

    plt.tight_layout()

    save_path = os.path.join('..', 'figures', f'ancova_model.png')
    plt.savefig(save_path)
    plt.show()