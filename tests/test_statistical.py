"""End-to-end validation: flat-bet basic strategy must show the house edge."""

import numpy as np
import pytest

from perfect_blackjack.cards import Shoe
from perfect_blackjack.engine import BlackjackEngine
from perfect_blackjack.rules import RuleSet
from perfect_blackjack.strategy_play import BasicStrategy

ROUNDS = 1_000_000


@pytest.mark.slow
def test_flat_bet_basic_strategy_loses_about_half_a_percent():
    rules = RuleSet()
    engine = BlackjackEngine(rules, BasicStrategy())
    shoe = Shoe(rules, np.random.default_rng(2026))

    net = 0.0
    for _ in range(ROUNDS):
        if shoe.needs_shuffle:
            shoe.shuffle()
        net += engine.play_round(shoe, 1.0).net

    # Standard error over a million rounds is about 0.11%, so the published
    # -0.46% for these rules must land inside this band.
    assert -0.008 < net / ROUNDS < -0.002
