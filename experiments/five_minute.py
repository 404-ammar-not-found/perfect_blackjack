"""Five-minute significance run: two questions the 100x100 headline run cannot answer.

Q1  Is the counted game actually +EV?  Flat betting (control) vs the bet-spread
    ramp, non-compounding (huge bankroll), so every shoe is an iid sample and the
    edge per unit wagered gets a real standard error.
Q2  Which betting model grows fastest?  Three models over the same shoes at a
    realistic bankroll, compared *paired* per portfolio -- portfolio i sees the
    same cards in all three arms, so the paired SE is far tighter than the
    marginal one.

Basic strategy throughout: the exact composition-dependent solver runs ~5000x
slower, so five minutes of it would be less definitive, not more. CD-optimal is
worth roughly +0.1%/hand over basic, which does not move either verdict.

    python experiments/five_minute.py
"""

import time

import numpy as np

from perfect_blackjack.betting import (BetSpreadBetting, BettingStrategy,
                                       FractionalKellyBetting, KellyBetting)
from perfect_blackjack.rules import RuleSet
from perfect_blackjack.simulate import run_simulation
from perfect_blackjack.strategy_play import basic_strategy_factory

SEED = 20260806
RULES = RuleSet()
PORTFOLIOS = 5000
SHOES = 100
FLAT_BANKROLL = 1e9      # large enough that nothing compounds or busts
REAL_BANKROLL = 10_000.0


class FlatBetting(BettingStrategy):
    """Control arm: one table unit every round, count ignored."""

    def bet(self, true_count: float, bankroll: float) -> float:
        return self._clamp(self.rules.table_min, bankroll)


def run(name, betting_factory, bankroll):
    started = time.perf_counter()
    result = run_simulation(name, RULES, basic_strategy_factory, betting_factory,
                            bankroll, PORTFOLIOS, SHOES, SEED, workers=0)
    print(f"  {name:<18} {result.hands:>12,} hands  "
          f"{time.perf_counter() - started:5.1f}s")
    return result


def per_shoe(result):
    return np.diff(result.trajectories, axis=1).ravel()


def edge(result):
    """Edge per unit wagered, in percent, with its standard error."""
    nets = per_shoe(result)
    wager_per_shoe = result.wagered / nets.size
    return (100 * nets.mean() / wager_per_shoe,
            100 * nets.std(ddof=1) / np.sqrt(nets.size) / wager_per_shoe)


def paired(a, b):
    """Mean of a - b with its standard error, paired sample by sample."""
    diff = a - b
    return diff.mean(), diff.std(ddof=1) / np.sqrt(diff.size)


def ci(mean, se, unit=""):
    return (f"{mean:+.4f}{unit} +/- {se:.4f}  "
            f"[{mean - 1.96 * se:+.4f}, {mean + 1.96 * se:+.4f}]  "
            f"t={mean / se:+.1f}")


def main():
    started = time.perf_counter()
    print(f"Q1  edge measurement -- {PORTFOLIOS:,} x {SHOES} shoes per arm, "
          f"flat bankroll (no compounding)")
    flat = run("Flat (control)", FlatBetting, FLAT_BANKROLL)
    spread = run("Bet spread", BetSpreadBetting, FLAT_BANKROLL)

    print(f"\nQ2  growth ranking -- {PORTFOLIOS:,} x {SHOES} shoes per arm, "
          f"${REAL_BANKROLL:,.0f} bankroll")
    models = [("Kelly", KellyBetting),
              ("Fractional Kelly", FractionalKellyBetting),
              ("Bet spread", BetSpreadBetting)]
    grown = [run(name, factory, REAL_BANKROLL) for name, factory in models]

    print("\n" + "=" * 78)
    print("Q1  IS THE COUNTED GAME +EV?   (edge per unit wagered, %)")
    print("=" * 78)
    for result in (flat, spread):
        mean, se = edge(result)
        print(f"  {result.strategy_name:<18} {ci(mean, se, '%')}")
    mean, se = paired(per_shoe(spread), per_shoe(flat))
    print(f"  {'spread - flat':<18} {ci(mean, se, ' $/shoe')}   (paired)")

    print("\n" + "=" * 78)
    print("Q2  WHICH BETTING MODEL GROWS FASTEST?   (after 100 shoes)")
    print("=" * 78)
    print(f"  {'Strategy':<18} {'mean $':>10} {'+/- SE':>8} {'median $':>10} "
          f"{'profit%':>8} {'ruin%':>7}")
    finals = {}
    for result in grown:
        final = result.trajectories[:, -1]
        finals[result.strategy_name] = final
        se = final.std(ddof=1) / np.sqrt(final.size)
        ruin = (result.trajectories.min(axis=1) < RULES.table_min).mean() * 100
        print(f"  {result.strategy_name:<18} {final.mean():>10,.0f} {se:>8,.0f} "
              f"{np.median(final):>10,.0f} "
              f"{(final > REAL_BANKROLL).mean() * 100:>7.1f}% {ruin:>6.1f}%")
    names = list(finals)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            mean, se = paired(finals[left], finals[right])
            print(f"  {left} - {right}: {ci(mean, se, ' $')}   (paired)")

    print(f"\n(|t| > 3 means the sign is not luck.  "
          f"total {time.perf_counter() - started:.0f}s)")


if __name__ == "__main__":
    main()
