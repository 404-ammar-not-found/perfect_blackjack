"""Shoe of cards with Hi-Lo counting.

Ranks are ints 1..10 where 1 is an ace and 10 is the ten-group (T/J/Q/K).
A composition is a 10-tuple of remaining counts indexed [rank - 1].
"""

import numpy as np

from .rules import RuleSet

HI_LO_VALUES: dict[int, int] = {
    1: -1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 0, 8: 0, 9: 0, 10: -1,
}

# Ten-group holds T/J/Q/K, so 16 per deck against 4 for every other rank.
_PER_DECK = np.array([4] * 9 + [16], dtype=np.int64)


class Shoe:
    """Multi-deck shoe dealt without replacement, tracking the Hi-Lo count."""

    def __init__(self, rules: RuleSet, rng: np.random.Generator) -> None:
        self.rules = rules
        self.rng = rng
        self.total_cards = int(_PER_DECK.sum()) * rules.decks
        self.shuffle()

    @property
    def cards_remaining(self) -> int:
        return int(self.counts.sum())

    @property
    def decks_remaining(self) -> float:
        return max(self.cards_remaining / 52.0, 0.5)

    @property
    def running_count(self) -> int:
        return self._running_count

    @property
    def true_count(self) -> float:
        return self._running_count / self.decks_remaining

    @property
    def needs_shuffle(self) -> bool:
        dealt = self.total_cards - self.cards_remaining
        return dealt / self.total_cards >= self.rules.penetration

    def shuffle(self) -> None:
        self.counts = _PER_DECK * self.rules.decks
        self._running_count = 0

    def deal(self) -> int:
        cumulative = np.cumsum(self.counts)
        draw = self.rng.integers(cumulative[-1])
        rank = int(np.searchsorted(cumulative, draw, side="right")) + 1
        self.counts[rank - 1] -= 1
        self._running_count += HI_LO_VALUES[rank]
        return rank

    def composition(self) -> tuple[int, ...]:
        return tuple(int(c) for c in self.counts)
