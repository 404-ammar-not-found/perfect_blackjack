"""CD-optimal play against basic strategy, and one composition-dependent flip."""

import pytest

from perfect_blackjack.dealer import DealerSolver
from perfect_blackjack.hand import Hand
from perfect_blackjack.rules import RuleSet
from perfect_blackjack.strategy_play import (
    Action, BasicStrategy, CompositionDependentStrategy,
    NativeCompositionStrategy)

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


def _native_or_skip(rules: RuleSet):
    try:
        return NativeCompositionStrategy(rules)
    except OSError as exc:  # pragma: no cover - depends on the build
        pytest.skip(f"C++ solver not built: {exc}")


BACKENDS = ["python", "native"]


def build_backend(name: str, rules: RuleSet = RULES):
    if name == "python":
        return CompositionDependentStrategy(DealerSolver(rules), rules)
    return _native_or_skip(rules)


@pytest.fixture(scope="module", params=BACKENDS)
def cd(request):
    """Every CD assertion below runs against both solver implementations."""
    return build_backend(request.param)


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


def test_surrender_matches_across_backends():
    """RuleSet(surrender=True) builds a second engine; check that path too."""
    rules = RuleSet(surrender=True)
    python = build_backend("python", rules)
    native = build_backend("native", rules)
    comp = remaining([10, 6], 10)
    for cards, can_surrender in (([10, 6], True), ([10, 10], True),
                                 ([10, 6], False)):
        hand_comp = remaining(cards, 10)
        assert python.decide(Hand(cards), 10, hand_comp, rules, False, False,
                             can_surrender) == native.decide(
            Hand(cards), 10, hand_comp, rules, False, False, can_surrender)
    assert comp == remaining([10, 6], 10)


def test_backends_agree_on_every_decision_of_a_real_shoe():
    """The C++ solver must be a drop-in: same action, every time."""
    import numpy as np

    from perfect_blackjack.betting import BetSpreadBetting
    from perfect_blackjack.simulate import run_portfolio
    from perfect_blackjack.strategy_play import PlayStrategy

    python = build_backend("python")
    native = build_backend("native")
    seen = []

    class Compare(PlayStrategy):
        def decide(self, hand, upcard, comp, rules, *flags):
            chosen = python.decide(hand, upcard, comp, rules, *flags)
            assert native.decide(hand, upcard, comp, rules, *flags) is chosen
            seen.append(chosen)
            return chosen

    run_portfolio(RULES, Compare(), BetSpreadBetting(RULES), 10000.0, 3,
                  np.random.default_rng(7))
    assert len(seen) > 100, "shoe was too quiet to be a meaningful check"


def test_backends_produce_identical_trajectories():
    import numpy as np

    from perfect_blackjack.betting import BetSpreadBetting
    from perfect_blackjack.simulate import run_portfolio

    results = []
    for name in BACKENDS:
        trajectory, hands, wagered = run_portfolio(
            RULES, build_backend(name), BetSpreadBetting(RULES), 10000.0, 4,
            np.random.default_rng(7))
        results.append((list(trajectory), hands, wagered))

    assert results[0] == results[1]


@pytest.mark.parametrize("rules", [
    RuleSet(),
    RuleSet(dealer_hits_soft_17=True),
    RuleSet(double_after_split=False),
    RuleSet(surrender=True),
    RuleSet(decks=8),
], ids=["s17-das", "h17", "no-das", "surrender", "8-decks"])
def test_backends_produce_bit_identical_evs(rules):
    """Not just the same action: the same EV for every action, to the last bit."""
    import numpy as np

    from perfect_blackjack.betting import BetSpreadBetting
    from perfect_blackjack.simulate import run_portfolio
    from perfect_blackjack.strategy_play import PlayStrategy

    python = build_backend("python", rules)
    native = build_backend("native", rules)
    compared = []

    class Compare(PlayStrategy):
        def decide(self, hand, upcard, comp, rules, *flags):
            expected = python.evaluate(hand, upcard, comp, *flags)
            actual = native.evaluate(hand, upcard, comp, *flags)
            assert actual == expected, (
                f"{hand.cards} v {upcard}: " + ", ".join(
                    f"{a.value} {e.hex()} != {n.hex()}"
                    for (e, a), (n, _) in zip(expected, actual) if e != n))
            compared.append(len(expected))
            return max(expected, key=lambda option: option[0])[1]

    run_portfolio(rules, Compare(), BetSpreadBetting(rules), 10000.0, 2,
                  np.random.default_rng(11))
    assert len(compared) > 50, "too few decisions to be a meaningful check"


def test_eight_deck_shoe_with_every_ten_left_matches():
    """128 tens: one more than a signed byte holds. Random shoes rarely hit it."""
    rules = RuleSet(decks=8)
    comp = remaining([2, 3], 4, [32] * 9 + [128])
    assert comp[9] == 128
    hand = Hand([2, 3])
    assert (build_backend("native", rules).evaluate(hand, 4, comp, True, False, False)
            == build_backend("python", rules).evaluate(hand, 4, comp, True, False, False))
