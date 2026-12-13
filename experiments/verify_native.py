"""Full-scale check that the C++ solver's EVs are bit-identical to the Python ones.

Replays the headline run's shoes (default seed, 100 portfolios x 100 shoes) and,
at every decision, compares every action's EV from both solvers with ==. All
three betting models see the same shoes, so one model covers the run's decisions.
The Python solver is ~110x slower: expect ~45 minutes on 12 cores.

    python experiments/verify_native.py
"""

import sys
import time

from perfect_blackjack.betting import BetSpreadBetting
from perfect_blackjack.config import SimConfig
from perfect_blackjack.dealer import DealerSolver
from perfect_blackjack.rules import RuleSet
from perfect_blackjack.simulate import run_simulation
from perfect_blackjack.strategy_play import (
    CompositionDependentStrategy, NativeCompositionStrategy, PlayStrategy)


class Compare(PlayStrategy):
    """Plays the Python solver's choice; raises on the first EV that differs."""

    def __init__(self, rules: RuleSet) -> None:
        self.python = CompositionDependentStrategy(DealerSolver(rules), rules)
        self.native = NativeCompositionStrategy(rules)

    def decide(self, hand, upcard, comp, rules, *flags):
        expected = self.python.evaluate(hand, upcard, comp, *flags)
        actual = self.native.evaluate(hand, upcard, comp, *flags)
        if actual != expected:
            raise AssertionError(f"{hand.cards} v {upcard} {comp}: "
                                 f"{expected} != {actual}")
        return max(expected, key=lambda option: option[0])[1]


def main() -> int:
    config, rules = SimConfig(), RuleSet()
    started = time.perf_counter()
    result = run_simulation("verify", rules, Compare, BetSpreadBetting,
                            config.bankroll, config.portfolios, config.shoes,
                            config.seed, workers=0)
    # A mismatch raises inside a worker and surfaces here, so reaching this
    # line means every EV of every decision matched.
    print(f"bit-identical: {result.hands:,} hands, "
          f"{time.perf_counter() - started:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
