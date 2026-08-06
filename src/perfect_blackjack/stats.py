"""Summary statistics over simulated bankroll trajectories."""

from dataclasses import dataclass

import numpy as np

from .simulate import SimulationResult

# Bankroll below which a portfolio can no longer make a legal bet; matches the
# default table minimum.
RUIN_THRESHOLD: float = 10.0


@dataclass
class Statistics:
    strategy_name: str
    ev_per_hand: float
    ev_per_hundred_hands: float
    sd_per_hand: float
    n_zero: float
    risk_of_ruin: float
    pct_profitable: float
    median_final: float
    mean_final: float
    p5_final: float
    p95_final: float


def summarise(result: SimulationResult, starting_bankroll: float) -> Statistics:
    trajectories = result.trajectories
    portfolios, columns = trajectories.shape
    shoes = columns - 1
    final = trajectories[:, -1]

    net = float(final.sum() - trajectories[:, 0].sum())
    ev_per_hand = net / result.hands if result.hands else 0.0

    # Per-hand SD is inferred from per-shoe results: hands within a shoe are
    # near-independent, so the shoe variance is hands-per-shoe times the hand
    # variance.
    per_shoe = np.diff(trajectories, axis=1).ravel()
    hands_per_shoe = result.hands / (portfolios * shoes) if shoes else 0.0
    sd_per_hand = (float(per_shoe.std(ddof=1)) / np.sqrt(hands_per_shoe)
                   if hands_per_shoe > 0 else 0.0)

    n_zero = (sd_per_hand / ev_per_hand) ** 2 if ev_per_hand > 0 else float("inf")

    return Statistics(
        strategy_name=result.strategy_name,
        ev_per_hand=ev_per_hand,
        ev_per_hundred_hands=ev_per_hand * 100.0,
        sd_per_hand=sd_per_hand,
        n_zero=n_zero,
        risk_of_ruin=float((trajectories.min(axis=1) < RUIN_THRESHOLD).mean()),
        pct_profitable=float((final > starting_bankroll).mean()) * 100.0,
        median_final=float(np.median(final)),
        mean_final=float(final.mean()),
        p5_final=float(np.percentile(final, 5)),
        p95_final=float(np.percentile(final, 95)),
    )


_COLUMNS: tuple[tuple[str, str], ...] = (
    ("strategy_name", "Strategy"),
    ("ev_per_hand", "EV/hand"),
    ("ev_per_hundred_hands", "EV/100"),
    ("sd_per_hand", "SD/hand"),
    ("n_zero", "N0"),
    ("risk_of_ruin", "Ruin"),
    ("pct_profitable", "Profit%"),
    ("median_final", "Median"),
    ("mean_final", "Mean"),
    ("p5_final", "P5"),
    ("p95_final", "P95"),
)


def format_table(stats: list[Statistics]) -> str:
    rows = [[label for _, label in _COLUMNS]]
    for stat in stats:
        row = []
        for field, _ in _COLUMNS:
            value = getattr(stat, field)
            if isinstance(value, str):
                row.append(value)
            elif value == float("inf"):
                row.append("inf")
            else:
                row.append(f"{value:,.2f}")
        rows.append(row)

    widths = [max(len(row[i]) for row in rows) for i in range(len(_COLUMNS))]
    lines = [
        "  ".join(cell.ljust(w) if i == 0 else cell.rjust(w)
                  for i, (cell, w) in enumerate(zip(row, widths)))
        for row in rows
    ]
    lines.insert(1, "-" * len(lines[0]))
    return "\n".join(lines)
