"""Bankroll trajectory figures."""

from pathlib import Path

import matplotlib

# Figures are written to disk, never shown, so no GUI backend is required.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .simulate import SimulationResult  # noqa: E402

_DPI = 150
_COLOURS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd")


def _bands(trajectories: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (np.median(trajectories, axis=0),
            np.percentile(trajectories, 5, axis=0),
            np.percentile(trajectories, 95, axis=0))


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=_DPI)
    plt.close(fig)


def plot_trajectories(results: list[SimulationResult], starting_bankroll: float,
                      path: Path) -> None:
    """One subplot per strategy: every portfolio, the median, and a 5-95 band."""
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5),
                             sharex=True, sharey=True, squeeze=False)

    for ax, result, colour in zip(axes[0], results, _COLOURS):
        shoes = np.arange(result.trajectories.shape[1])
        median, low, high = _bands(result.trajectories)

        ax.plot(shoes, result.trajectories.T, color=colour, lw=0.5, alpha=0.15)
        ax.fill_between(shoes, low, high, color=colour, alpha=0.2,
                        label="5th-95th percentile")
        ax.plot(shoes, median, color=colour, lw=2.5, label="median")
        ax.axhline(starting_bankroll, color="black", ls="--", lw=1,
                   label="break-even")

        ax.set_title(f"{result.strategy_name} "
                     f"({result.trajectories.shape[0]} portfolios)")
        ax.set_xlabel("Shoes played")
        ax.legend(loc="upper left", fontsize="small")

    axes[0][0].set_ylabel("Bankroll")
    _save(fig, path)


def plot_comparison(results: list[SimulationResult], starting_bankroll: float,
                    path: Path) -> None:
    """Median bankroll per strategy with 5-95 percentile bands overlaid."""
    fig, ax = plt.subplots(figsize=(9, 6))

    for result, colour in zip(results, _COLOURS):
        shoes = np.arange(result.trajectories.shape[1])
        median, low, high = _bands(result.trajectories)
        ax.fill_between(shoes, low, high, color=colour, alpha=0.15)
        ax.plot(shoes, median, color=colour, lw=2.0,
                label=f"{result.strategy_name} (median)")

    ax.axhline(starting_bankroll, color="black", ls="--", lw=1,
               label="break-even")
    ax.set_title("Betting models compared")
    ax.set_xlabel("Shoes played")
    ax.set_ylabel("Bankroll")
    ax.legend(loc="upper left", fontsize="small")
    _save(fig, path)
