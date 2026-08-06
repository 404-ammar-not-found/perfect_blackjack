"""Exact dealer distribution against published 6-deck values."""

import pytest

from perfect_blackjack.dealer import DEALER_OUTCOMES, DealerSolver
from perfect_blackjack.rules import RuleSet

FULL = (24,) * 9 + (96,)

# Published 6-deck S17 dealer bust rates, naturals included.
PUBLISHED_BUST = {
    2: 0.354, 3: 0.374, 4: 0.397, 5: 0.416, 6: 0.423,
    7: 0.262, 8: 0.245, 9: 0.228, 10: 0.212, 1: 0.117,
}


def after_upcard(upcard: int) -> tuple[int, ...]:
    comp = list(FULL)
    comp[upcard - 1] -= 1
    return tuple(comp)


@pytest.mark.parametrize("upcard", list(PUBLISHED_BUST))
@pytest.mark.parametrize("exclude_blackjack", [False, True])
def test_distribution_sums_to_one(upcard, exclude_blackjack):
    dist = DealerSolver(RuleSet()).distribution(
        upcard, after_upcard(upcard), exclude_blackjack)
    assert len(dist) == len(DEALER_OUTCOMES)
    assert sum(dist) == pytest.approx(1.0)


@pytest.mark.parametrize("upcard,expected", PUBLISHED_BUST.items())
def test_bust_rate_matches_published_values(upcard, expected):
    dist = DealerSolver(RuleSet()).distribution(
        upcard, after_upcard(upcard), exclude_blackjack=False)
    assert dist[5] == pytest.approx(expected, abs=0.01)


def test_excluding_naturals_only_moves_ten_and_ace():
    solver = DealerSolver(RuleSet())
    for upcard in (2, 5, 7, 9):
        comp = after_upcard(upcard)
        assert solver.distribution(upcard, comp, True) == pytest.approx(
            solver.distribution(upcard, comp, False))
    for upcard in (1, 10):
        comp = after_upcard(upcard)
        # A dealt natural is the one hand that never busts, so conditioning it
        # away must raise the bust rate.
        assert (solver.distribution(upcard, comp, True)[5]
                > solver.distribution(upcard, comp, False)[5])
        # ... and must strip the natural out of the 21 bucket.
        assert (solver.distribution(upcard, comp, True)[4]
                < solver.distribution(upcard, comp, False)[4])


def test_h17_busts_more_often_on_ace_and_six():
    s17 = DealerSolver(RuleSet(dealer_hits_soft_17=False))
    h17 = DealerSolver(RuleSet(dealer_hits_soft_17=True))
    for upcard in (1, 6):
        comp = after_upcard(upcard)
        assert (h17.distribution(upcard, comp, False)[5]
                > s17.distribution(upcard, comp, False)[5])
    # Standing on hard 17 is unaffected by the soft-17 rule.
    comp = after_upcard(7)
    assert h17.distribution(7, comp, False) == pytest.approx(
        s17.distribution(7, comp, False))


def test_h17_never_finishes_on_a_soft_seventeen():
    h17 = DealerSolver(RuleSet(dealer_hits_soft_17=True))
    s17 = DealerSolver(RuleSet(dealer_hits_soft_17=False))
    comp = after_upcard(1)
    assert (h17.distribution(1, comp, False)[0]
            < s17.distribution(1, comp, False)[0])
