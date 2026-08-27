"""Shoe of cards with Hi-Lo counting.

Ranks are ints 1..10 where 1 is an ace and 10 is the ten-group (T/J/Q/K).
A composition is a 10-tuple of remaining counts indexed [rank - 1].
"""

from numpy.random import Generator

from .rules import RuleSet

HI_LO_VALUES: dict[int, int] = {
    1: -1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 0, 8: 0, 9: 0, 10: -1,
}

# Same values indexed by rank - 1, so deal() can skip the dict lookup.
_HI_LO_BY_INDEX = [HI_LO_VALUES[rank] for rank in range(1, 11)]

# Ten-group holds T/J/Q/K, so 16 per deck against 4 for every other rank.
_PER_DECK = [4] * 9 + [16]


class Shoe:
    """Multi-deck shoe dealt without replacement, tracking the Hi-Lo count."""

    def __init__(self, rules: RuleSet, rng: Generator) -> None:
        self.rules = rules
        self.rng = rng
        self.total_cards = sum(_PER_DECK) * rules.decks
        self.shuffle()

    @property
    def cards_remaining(self) -> int:
        return sum(self.counts)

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
        self.counts = [count * self.rules.decks for count in _PER_DECK]
        self._running_count = 0

    def deal(self) -> int:
        # Ten buckets, so a running subtraction beats cumsum/searchsorted: the
        # numpy call overhead dwarfs the work at this size.
        counts = self.counts
        draw = int(self.rng.integers(sum(counts)))
        rank = 0
        while True:
            draw -= counts[rank]
            if draw < 0:
                break
            rank += 1
        counts[rank] -= 1
        self._running_count += _HI_LO_BY_INDEX[rank]
        return rank + 1

    def composition(self) -> tuple[int, ...]:
        return tuple(self.counts)
