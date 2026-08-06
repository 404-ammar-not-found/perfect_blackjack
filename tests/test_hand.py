"""Hand totalling, ace demotion, and split eligibility."""

from perfect_blackjack.hand import Hand


def test_hard_total():
    assert Hand([10, 7]).total == 17
    assert not Hand([10, 7]).is_soft


def test_soft_total_counts_the_ace_as_eleven():
    hand = Hand([1, 6])
    assert hand.total == 17
    assert hand.is_soft


def test_ace_demotes_when_the_soft_total_would_bust():
    hand = Hand([1, 6])
    hand.add(10)
    assert hand.total == 17
    assert not hand.is_soft


def test_second_ace_is_always_hard():
    assert Hand([1, 1]).total == 12
    assert Hand([1, 1, 9]).total == 21
    assert Hand([1, 1, 9]).is_soft
    assert Hand([1, 1, 9, 10]).total == 21


def test_blackjack_requires_exactly_two_cards():
    assert Hand([1, 10]).is_blackjack
    assert Hand([10, 1]).is_blackjack
    assert not Hand([1, 5, 5]).is_blackjack
    assert not Hand([10, 10]).is_blackjack


def test_bust():
    assert Hand([10, 10, 5]).is_bust
    assert Hand([10, 10, 5]).total == 25
    assert not Hand([10, 10, 1]).is_bust


def test_split_eligibility():
    assert Hand([8, 8]).can_split
    assert Hand([1, 1]).can_split
    assert not Hand([10, 9]).can_split
    assert not Hand([8, 8, 8]).can_split
