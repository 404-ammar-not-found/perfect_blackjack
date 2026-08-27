"""Shoe composition, dealing without replacement, and Hi-Lo counting."""

import numpy as np
import pytest

from perfect_blackjack.cards import HI_LO_VALUES, Shoe
from perfect_blackjack.rules import RuleSet


def make_shoe(rules: RuleSet | None = None) -> Shoe:
    return Shoe(rules or RuleSet(), np.random.default_rng(1))


def force_deal(shoe: Shoe, rank: int) -> int:
    """Deal a chosen rank by momentarily leaving only that rank in the shoe."""
    saved = shoe.counts.copy()
    shoe.counts[:] = [0] * 10
    shoe.counts[rank - 1] = 1
    dealt = shoe.deal()
    saved[rank - 1] -= 1
    shoe.counts[:] = saved
    return dealt


def test_fresh_shoe_composition():
    shoe = make_shoe()
    assert shoe.composition() == (24,) * 9 + (96,)
    assert shoe.cards_remaining == 312
    assert shoe.decks_remaining == 6.0
    assert shoe.running_count == 0


def test_deck_count_scales_with_rules():
    shoe = make_shoe(RuleSet(decks=2))
    assert shoe.composition() == (8,) * 9 + (32,)
    assert shoe.cards_remaining == 104


def test_deal_is_without_replacement():
    shoe = make_shoe()
    dealt = [shoe.deal() for _ in range(312)]
    assert shoe.cards_remaining == 0
    assert shoe.composition() == (0,) * 10
    for rank in range(1, 10):
        assert dealt.count(rank) == 24
    assert dealt.count(10) == 96


def test_hi_lo_over_known_sequence():
    shoe = make_shoe()
    sequence = [5, 5, 10, 1, 7, 2, 6, 10, 9, 10]
    for rank in sequence:
        assert force_deal(shoe, rank) == rank
    # +1 +1 -1 -1 0 +1 +1 -1 0 -1
    assert shoe.running_count == 0
    assert sum(HI_LO_VALUES[r] for r in sequence) == 0

    for rank in (3, 4, 5):
        force_deal(shoe, rank)
    assert shoe.running_count == 3


def test_true_count_divides_by_decks_not_cards():
    shoe = make_shoe()
    for _ in range(156):
        shoe.deal()
    assert shoe.decks_remaining == 3.0
    assert shoe.true_count == pytest.approx(shoe.running_count / 3.0)


def test_decks_remaining_floors_at_half_a_deck():
    shoe = make_shoe()
    for _ in range(312):
        shoe.deal()
    assert shoe.decks_remaining == 0.5


def test_penetration_triggers_at_the_configured_fraction():
    shoe = make_shoe()
    for _ in range(233):
        shoe.deal()
    assert not shoe.needs_shuffle
    shoe.deal()
    assert shoe.needs_shuffle


def test_full_drain_returns_running_count_to_zero():
    shoe = make_shoe()
    for _ in range(312):
        shoe.deal()
    assert shoe.running_count == 0


def test_shuffle_resets_counts_and_running_count():
    shoe = make_shoe()
    for _ in range(100):
        shoe.deal()
    shoe.shuffle()
    assert shoe.composition() == (24,) * 9 + (96,)
    assert shoe.running_count == 0
    assert not shoe.needs_shuffle
