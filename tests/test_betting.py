"""Bet sizing across the three models."""

import pytest

from perfect_blackjack.betting import (
    HAND_VARIANCE, BetSpreadBetting, FractionalKellyBetting, KellyBetting)
from perfect_blackjack.edge import betting_edge
from perfect_blackjack.rules import RuleSet

RULES = RuleSet()
BANKROLL = 10_000.0


def test_kelly_stakes_edge_over_variance():
    bet = KellyBetting(RULES).bet(true_count=5.0, bankroll=BANKROLL)
    assert bet == pytest.approx(betting_edge(5.0) / HAND_VARIANCE * BANKROLL)
    assert bet == pytest.approx(153.85, abs=0.01)


def test_kelly_is_twice_half_kelly_when_unclamped():
    for true_count in (3.0, 5.0, 8.0):
        full = KellyBetting(RULES).bet(true_count, BANKROLL)
        half = FractionalKellyBetting(RULES).bet(true_count, BANKROLL)
        assert RULES.table_min < half < full < RULES.table_max
        assert full == pytest.approx(2.0 * half)


def test_fraction_scales_the_stake():
    quarter = FractionalKellyBetting(RULES, fraction=0.25).bet(8.0, BANKROLL)
    half = FractionalKellyBetting(RULES, fraction=0.5).bet(8.0, BANKROLL)
    assert quarter == pytest.approx(half / 2.0)


@pytest.mark.parametrize("true_count,units", [
    (-3.0, 1), (0.0, 1), (1.0, 1), (2.0, 2), (3.0, 4), (4.0, 8),
    (5.0, 12), (9.0, 12),
])
def test_bet_spread_ramp(true_count, units):
    assert BetSpreadBetting(RULES, unit=10.0).bet(true_count, BANKROLL) == 10.0 * units


@pytest.mark.parametrize("model", [
    KellyBetting(RULES), FractionalKellyBetting(RULES),
    BetSpreadBetting(RULES),
])
def test_bets_are_monotone_in_the_true_count(model):
    bets = [model.bet(tc, BANKROLL) for tc in range(-5, 11)]
    assert bets == sorted(bets)
    assert bets[-1] > bets[0]


@pytest.mark.parametrize("model", [
    KellyBetting(RULES), FractionalKellyBetting(RULES),
    BetSpreadBetting(RULES),
])
def test_negative_edge_still_posts_the_table_minimum(model):
    assert model.bet(-4.0, BANKROLL) == RULES.table_min


@pytest.mark.parametrize("model", [
    KellyBetting(RULES), FractionalKellyBetting(RULES),
    BetSpreadBetting(RULES, unit=500.0),
])
def test_bets_are_clamped_to_the_table_maximum(model):
    assert model.bet(20.0, 10_000_000.0) == RULES.table_max


def test_bet_never_exceeds_bankroll():
    assert BetSpreadBetting(RULES, unit=10.0).bet(6.0, 50.0) == 50.0


def test_bankroll_below_the_table_minimum_bets_nothing():
    for model in (KellyBetting(RULES), FractionalKellyBetting(RULES),
                  BetSpreadBetting(RULES)):
        assert model.bet(10.0, 9.99) == 0.0
        assert model.bet(-10.0, 0.0) == 0.0
