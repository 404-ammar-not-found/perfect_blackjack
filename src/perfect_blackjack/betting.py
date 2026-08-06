"""Bet-sizing models driven by the true count."""

from abc import ABC, abstractmethod

from .edge import betting_edge
from .rules import RuleSet

# Per-unit variance of a blackjack hand, inflated above 1.0 by doubles,
# splits and the 3:2 natural.
HAND_VARIANCE: float = 1.3

# True count -> units wagered, the ramp a real counter plays off.
_SPREAD_RAMP: tuple[tuple[float, float], ...] = (
    (1.0, 1.0), (2.0, 2.0), (3.0, 4.0), (4.0, 8.0),
)
_SPREAD_MAX_UNITS = 12.0


class BettingStrategy(ABC):
    def __init__(self, rules: RuleSet) -> None:
        self.rules = rules

    @abstractmethod
    def bet(self, true_count: float, bankroll: float) -> float:
        """Wager for the coming round."""

    def _clamp(self, amount: float, bankroll: float) -> float:
        if bankroll < self.rules.table_min:
            return 0.0
        amount = min(amount, self.rules.table_max, bankroll)
        return max(amount, self.rules.table_min)


class KellyBetting(BettingStrategy):
    """Full Kelly: stake the edge-to-variance ratio of the current bankroll."""

    def bet(self, true_count: float, bankroll: float) -> float:
        edge = betting_edge(true_count)
        return self._clamp(max(edge, 0.0) / HAND_VARIANCE * bankroll, bankroll)


class FractionalKellyBetting(BettingStrategy):
    """Kelly scaled down, trading growth for a far lower risk of ruin."""

    def __init__(self, rules: RuleSet, fraction: float = 0.5) -> None:
        super().__init__(rules)
        self.fraction = fraction

    def bet(self, true_count: float, bankroll: float) -> float:
        edge = betting_edge(true_count)
        stake = self.fraction * max(edge, 0.0) / HAND_VARIANCE * bankroll
        return self._clamp(stake, bankroll)


class BetSpreadBetting(BettingStrategy):
    """Fixed true-count ramp in table units."""

    def __init__(self, rules: RuleSet, unit: float = 10.0) -> None:
        super().__init__(rules)
        self.unit = unit

    def bet(self, true_count: float, bankroll: float) -> float:
        units = _SPREAD_MAX_UNITS
        for threshold, ramp_units in _SPREAD_RAMP:
            if true_count <= threshold:
                units = ramp_units
                break
        return self._clamp(units * self.unit, bankroll)
