"""CD-optimal play against basic strategy, and one composition-dependent flip."""

import pytest

from perfect_blackjack.dealer import DealerSolver
from perfect_blackjack.hand import Hand
from perfect_blackjack.rules import RuleSet
from perfect_blackjack.strategy_play import (
    Action, BasicStrategy, CompositionDependentStrategy)

RULES = RuleSet()
FULL = [24] * 9 + [96]

CLASSIC = [
    ([10, 6], 10, Action.HIT),
    ([4, 8], 4, Action.STAND),
    ([5, 6], 10, Action.DOUBLE),
    ([1, 7], 9, Action.HIT),
    ([1, 7], 3, Action.DOUBLE),
    ([8, 8], 10, Action.SPLIT),
    ([10, 10], 6, Action.STAND),
    ([5, 5], 6, Action.DOUBLE),
]


@pytest.fixture(scope="module")
def cd() -> CompositionDependentStrategy:
    return CompositionDependentStrategy(DealerSolver(RULES), RULES)


def remaining(cards: list[int], upcard: int,
              base: list[int] | None = None) -> tuple[int, ...]:
    comp = list(base or FULL)
    for rank in cards + [upcard]:
        comp[rank - 1] -= 1
    return tuple(comp)


@pytest.mark.parametrize("cards,upcard,expected", CLASSIC)
def test_cd_optimal_reproduces_basic_strategy_off_the_top(cd, cards, upcard, expected):
    hand = Hand(cards)
    comp = remaining(cards, upcard)
    assert cd.decide(hand, upcard, comp, RULES, True, True, False) == expected
    assert BasicStrategy().decide(
        hand, upcard, comp, RULES, True, True, False) == expected


def test_sixteen_versus_ten_flips_to_stand_in_a_ten_rich_shoe(cd):
    """Removing small cards makes hitting 16 more likely to bust than it is worth."""
    stripped = [24] + [16] * 5 + [24, 24, 24, 96]
    assert cd.decide(Hand([10, 6]), 10, remaining([10, 6], 10), RULES,
                     False, False, False) == Action.HIT
    assert cd.decide(Hand([10, 6]), 10, remaining([10, 6], 10, stripped), RULES,
                     False, False, False) == Action.STAND


def test_twelve_versus_four_depends_on_the_player_cards(cd):
    """The known CD exception: (10,2) hits where (4,8) and (5,7) stand."""
    assert cd.decide(Hand([10, 2]), 4, remaining([10, 2], 4), RULES,
                     False, False, False) == Action.HIT
    for cards in ([4, 8], [5, 7]):
        assert cd.decide(Hand(cards), 4, remaining(cards, 4), RULES,
                         False, False, False) == Action.STAND


def test_surrender_is_taken_only_when_it_beats_playing_on(cd):
    rules = RuleSet(surrender=True)
    comp = remaining([10, 6], 10)
    assert cd.decide(Hand([10, 6]), 10, comp, rules,
                     False, False, True) == Action.SURRENDER
    assert cd.decide(Hand([10, 10]), 10, remaining([10, 10], 10), rules,
                     False, False, True) == Action.STAND
