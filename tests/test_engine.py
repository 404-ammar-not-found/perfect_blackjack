"""Round settlement on scripted deals."""

import numpy as np
import pytest

from perfect_blackjack.betting import BettingStrategy
from perfect_blackjack.cards import Shoe
from perfect_blackjack.engine import BlackjackEngine
from perfect_blackjack.rules import RuleSet
from perfect_blackjack.strategy_play import BasicStrategy

RULES = RuleSet()
BET = 10.0
FRESH = (24,) * 9 + (96,)


class ScriptedShoe:
    """Deals a fixed sequence so a round's outcome is fully determined."""

    def __init__(self, ranks: list[int]) -> None:
        self.ranks = ranks
        self.dealt = 0

    def deal(self) -> int:
        rank = self.ranks[self.dealt]
        self.dealt += 1
        return rank

    def composition(self) -> tuple[int, ...]:
        return FRESH


def play(ranks: list[int]):
    return BlackjackEngine(RULES, BasicStrategy()).play_round(
        ScriptedShoe(ranks), BET)


# Deal order: player card, dealer upcard, player card, dealer hole card.

def test_natural_pays_three_to_two():
    result = play([1, 2, 10, 5])
    assert result.net == pytest.approx(15.0)
    assert result.wagered == BET
    assert result.hands_played == 1


def test_both_naturals_push():
    assert play([1, 10, 10, 1]).net == 0.0


def test_dealer_natural_takes_the_bet():
    result = play([5, 1, 6, 10])
    assert result.net == -BET
    assert result.wagered == BET


def test_double_stakes_exactly_twice_the_bet():
    # 11 v 6 doubles, draws a ten for 21; dealer 16 draws a ten and busts.
    result = play([5, 6, 6, 10, 10, 10])
    assert result.wagered == 2 * BET
    assert result.net == pytest.approx(2 * BET)


def test_split_settles_two_hands_independently():
    # 8,8 v 6 splits into 18 and 15; the dealer busts, so both hands win.
    shoe = ScriptedShoe([8, 6, 8, 10, 10, 7, 10])
    result = BlackjackEngine(RULES, BasicStrategy()).play_round(shoe, BET)
    assert result.hands_played == 2
    assert result.wagered == 2 * BET
    assert result.net == pytest.approx(2 * BET)


def test_split_aces_draw_one_card_and_twenty_one_is_not_a_natural():
    shoe = ScriptedShoe([1, 6, 1, 9, 10, 10, 10])
    result = BlackjackEngine(RULES, BasicStrategy()).play_round(shoe, BET)
    assert result.hands_played == 2
    # 4 initial + 1 card to each split ace + 1 to the busting dealer.
    assert shoe.dealt == 7
    # Paid even money, not the 3:2 a natural would earn.
    assert result.net == pytest.approx(2 * BET)


class FlatBetting(BettingStrategy):
    def bet(self, true_count: float, bankroll: float) -> float:
        return self._clamp(BET, bankroll)


def test_play_shoe_reshuffles_and_stops_at_penetration():
    rules = RuleSet()
    shoe = Shoe(rules, np.random.default_rng(3))
    for _ in range(300):
        shoe.deal()
    result = BlackjackEngine(rules, BasicStrategy()).play_shoe(
        shoe, FlatBetting(rules), 10_000.0)
    assert shoe.needs_shuffle
    assert result.rounds > 20
    assert result.hands >= result.rounds
    assert result.bankroll == pytest.approx(10_000.0 + result.net)


def test_play_shoe_stops_when_the_bankroll_falls_below_the_table_minimum():
    rules = RuleSet()
    shoe = Shoe(rules, np.random.default_rng(4))
    result = BlackjackEngine(rules, BasicStrategy()).play_shoe(
        shoe, FlatBetting(rules), 5.0)
    assert result.rounds == 0
    assert result.bankroll == 5.0
    assert result.net == 0.0


def test_strategy_never_sees_the_dealer_hole_card():
    """The hole card is face down, so it must stay in the pool handed to the
    strategy: the dealer solver draws it itself."""
    rules = RuleSet()
    shoe = Shoe(rules, np.random.default_rng(11))
    totals: list[tuple[int, int]] = []

    class Spy(BasicStrategy):
        def decide(self, hand, upcard, comp, rules, can_double, can_split,
                   can_surrender):
            totals.append((sum(comp), shoe.cards_remaining))
            return super().decide(hand, upcard, comp, rules, can_double,
                                  can_split, can_surrender)

    engine = BlackjackEngine(rules, Spy())
    for _ in range(50):
        engine.play_round(shoe, BET)

    assert totals
    assert all(comp_total == remaining + 1 for comp_total, remaining in totals)
