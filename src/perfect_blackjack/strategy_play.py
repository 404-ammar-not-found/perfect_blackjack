"""Playing strategies: a fixed basic-strategy table and an exact EV solver."""

import ctypes
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path

from .dealer import MEMO_LIMIT, DealerSolver
from .hand import Hand
from .rules import RuleSet


class Action(Enum):
    STAND = "stand"
    HIT = "hit"
    DOUBLE = "double"
    SPLIT = "split"
    SURRENDER = "surrender"


class PlayStrategy(ABC):
    @abstractmethod
    def decide(self, hand: Hand, upcard: int, comp: tuple[int, ...], rules: RuleSet,
               can_double: bool, can_split: bool, can_surrender: bool) -> Action:
        ...


# Published 6-deck S17 DAS tables. Columns are dealer upcards 2..10 then ace.
# Codes: H hit, S stand, D double else hit, d double else stand, P split.
_HARD: dict[int, str] = {
    5: "HHHHHHHHHH",
    6: "HHHHHHHHHH",
    7: "HHHHHHHHHH",
    8: "HHHHHHHHHH",
    9: "HDDDDHHHHH",
    10: "DDDDDDDDHH",
    11: "DDDDDDDDDD",
    12: "HHSSSHHHHH",
    13: "SSSSSHHHHH",
    14: "SSSSSHHHHH",
    15: "SSSSSHHHHH",
    16: "SSSSSHHHHH",
    17: "SSSSSSSSSS",
    18: "SSSSSSSSSS",
    19: "SSSSSSSSSS",
    20: "SSSSSSSSSS",
    21: "SSSSSSSSSS",
}

_SOFT: dict[int, str] = {
    13: "HHHDDHHHHH",
    14: "HHHDDHHHHH",
    15: "HHDDDHHHHH",
    16: "HHDDDHHHHH",
    17: "HDDDDHHHHH",
    18: "dddddSSHHH",
    19: "SSSSSSSSSS",
    20: "SSSSSSSSSS",
    21: "SSSSSSSSSS",
}

_PAIRS: dict[int, str] = {
    1: "PPPPPPPPPP",
    2: "PPPPPPHHHH",
    3: "PPPPPPHHHH",
    4: "HHHPPHHHHH",
    5: "DDDDDDDDHH",
    6: "PPPPPHHHHH",
    7: "PPPPPPHHHH",
    8: "PPPPPPPPPP",
    9: "PPPPPSPPSS",
    10: "SSSSSSSSSS",
}


def _column(upcard: int) -> int:
    return 9 if upcard == 1 else upcard - 2


class BasicStrategy(PlayStrategy):
    """Fixed published 6-deck S17 DAS table; the fast baseline."""

    def decide(self, hand: Hand, upcard: int, comp: tuple[int, ...], rules: RuleSet,
               can_double: bool, can_split: bool, can_surrender: bool) -> Action:
        col = _column(upcard)

        if can_split and hand.can_split:
            code = _PAIRS[hand.cards[0]][col]
            if code == "P":
                return Action.SPLIT
        if hand.is_soft:
            code = _SOFT[hand.total][col]
        else:
            code = _HARD[min(max(hand.total, 5), 21)][col]

        if code == "D":
            return Action.DOUBLE if can_double else Action.HIT
        if code == "d":
            return Action.DOUBLE if can_double else Action.STAND
        return Action.STAND if code == "S" else Action.HIT


class CompositionDependentStrategy(PlayStrategy):
    """Exact EV argmax over legal actions, given the exact remaining composition."""

    def __init__(self, solver: DealerSolver, rules: RuleSet,
                 max_split_depth: int = 1) -> None:
        self.solver = solver
        self.rules = rules
        self.max_split_depth = max_split_depth
        self._play: dict[tuple[int, bool, int, tuple[int, ...]], float] = {}
        self._split: dict[tuple[int, int, tuple[int, ...], int], float] = {}

    def decide(self, hand: Hand, upcard: int, comp: tuple[int, ...], rules: RuleSet,
               can_double: bool, can_split: bool, can_surrender: bool) -> Action:
        options = self.evaluate(hand, upcard, comp, can_double, can_split,
                                can_surrender)
        return max(options, key=lambda option: option[0])[1]

    def evaluate(self, hand: Hand, upcard: int, comp: tuple[int, ...],
                 can_double: bool, can_split: bool,
                 can_surrender: bool) -> list[tuple[float, Action]]:
        """EV of every legal action, in stand/hit/double/split/surrender order."""
        hard = sum(hand.cards)
        ace = 1 in hand.cards

        options = [
            (self._ev_stand(hard, ace, upcard, comp), Action.STAND),
            (self._ev_hit(hard, ace, upcard, comp), Action.HIT),
        ]
        if can_double:
            options.append((self._ev_double(hard, ace, upcard, comp), Action.DOUBLE))
        if can_split and hand.can_split:
            options.append(
                (self._ev_split(hand.cards[0], upcard, comp, 1), Action.SPLIT))
        if can_surrender:
            options.append((-0.5, Action.SURRENDER))
        return options

    def _ev_stand(self, hard: int, ace: bool, upcard: int,
                  comp: tuple[int, ...]) -> float:
        total = hard + 10 if ace and hard + 10 <= 21 else hard
        if total > 21:
            return -1.0
        dist = self.solver.distribution(upcard, comp)
        ev = dist[5]
        for i, dealer_total in enumerate((17, 18, 19, 20, 21)):
            if total > dealer_total:
                ev += dist[i]
            elif total < dealer_total:
                ev -= dist[i]
        return ev

    def _ev_hit(self, hard: int, ace: bool, upcard: int,
                comp: tuple[int, ...]) -> float:
        remaining = sum(comp)
        if remaining == 0:
            return -1.0
        ev = 0.0
        for rank in range(1, 11):
            count = comp[rank - 1]
            if not count:
                continue
            child = comp[:rank - 1] + (count - 1,) + comp[rank:]
            ev += (count / remaining) * self._best(
                hard + rank, ace or rank == 1, upcard, child)
        return ev

    def _ev_double(self, hard: int, ace: bool, upcard: int,
                   comp: tuple[int, ...]) -> float:
        remaining = sum(comp)
        if remaining == 0:
            return -2.0
        ev = 0.0
        for rank in range(1, 11):
            count = comp[rank - 1]
            if not count:
                continue
            child = comp[:rank - 1] + (count - 1,) + comp[rank:]
            ev += (count / remaining) * self._ev_stand(
                hard + rank, ace or rank == 1, upcard, child)
        return 2.0 * ev

    def _best(self, hard: int, ace: bool, upcard: int,
              comp: tuple[int, ...]) -> float:
        total = hard + 10 if ace and hard + 10 <= 21 else hard
        if total > 21:
            return -1.0
        key = (hard, ace, upcard, comp)
        cached = self._play.get(key)
        if cached is None:
            cached = max(self._ev_stand(hard, ace, upcard, comp),
                         self._ev_hit(hard, ace, upcard, comp))
            if len(self._play) >= MEMO_LIMIT:
                self._play.clear()
            self._play[key] = cached
        return cached

    def _ev_split(self, rank: int, upcard: int, comp: tuple[int, ...],
                  depth: int) -> float:
        # Each split hand is valued independently against the same composition;
        # exact joint depletion across hands is deliberately not modelled.
        return 2.0 * self._split_hand(rank, upcard, comp, depth)

    def _split_hand(self, pair: int, upcard: int, comp: tuple[int, ...],
                    depth: int) -> float:
        key = (pair, upcard, comp, depth)
        cached = self._split.get(key)
        if cached is not None:
            return cached

        remaining = sum(comp)
        if remaining == 0:
            return -1.0

        ev = 0.0
        for rank in range(1, 11):
            count = comp[rank - 1]
            if not count:
                continue
            child = comp[:rank - 1] + (count - 1,) + comp[rank:]
            weight = count / remaining
            hard, ace = pair + rank, pair == 1 or rank == 1

            if rank == pair and depth < self.max_split_depth:
                value = 2.0 * self._split_hand(pair, upcard, child, depth + 1)
            elif pair == 1:
                value = self._ev_stand(hard, ace, upcard, child)
            else:
                value = self._best(hard, ace, upcard, child)
                if self.rules.double_after_split:
                    value = max(value, self._ev_double(hard, ace, upcard, child))
            ev += weight * value

        if len(self._split) >= MEMO_LIMIT:
            self._split.clear()
        self._split[key] = ev
        return ev


# Action codes returned by cd_decide, in the order _cdsolver.cpp documents.
_NATIVE_ACTIONS = (Action.STAND, Action.HIT, Action.DOUBLE, Action.SPLIT,
                   Action.SURRENDER)


def _load_native_library() -> ctypes.CDLL:
    """Find the compiled solver next to this package, or raise OSError."""
    directory = Path(__file__).parent
    for pattern in ("_cdsolver*.so", "_cdsolver*.dylib", "_cdsolver*.dll"):
        for path in sorted(directory.glob(pattern)):
            return ctypes.CDLL(str(path))
    raise OSError(f"no _cdsolver shared library in {directory}")


class NativeCompositionStrategy(PlayStrategy):
    """The C++ solver: same exact EVs as CompositionDependentStrategy, ~85x faster.

    The whole decision crosses in one call. Solving per dealer distribution
    instead would spend most of the win on ctypes overhead.
    """

    def __init__(self, rules: RuleSet, max_split_depth: int = 1) -> None:
        library = _load_native_library()
        library.cd_new.restype = ctypes.c_void_p
        library.cd_new.argtypes = [ctypes.c_int] * 3
        library.cd_free.argtypes = [ctypes.c_void_p]
        library.cd_decide.restype = ctypes.c_int
        library.cd_decide.argtypes = (
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)] + [ctypes.c_int] * 7)
        library.cd_evaluate.restype = None
        library.cd_evaluate.argtypes = (
            [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)] + [ctypes.c_int] * 7
            + [ctypes.POINTER(ctypes.c_double)])

        self.rules = rules
        self._library = library
        self._engine = ctypes.c_void_p(library.cd_new(
            int(rules.dealer_hits_soft_17), int(rules.double_after_split),
            max_split_depth))
        self._composition = (ctypes.c_int32 * 10)()
        self._evs = (ctypes.c_double * 5)()

    def decide(self, hand: Hand, upcard: int, comp: tuple[int, ...], rules: RuleSet,
               can_double: bool, can_split: bool, can_surrender: bool) -> Action:
        self._composition[:] = comp
        cards = hand.cards
        code = self._library.cd_decide(
            self._engine, self._composition,
            sum(cards), 1 if 1 in cards else 0, upcard, cards[0],
            int(can_double), int(can_split and hand.can_split),
            int(can_surrender))
        return _NATIVE_ACTIONS[code]

    def evaluate(self, hand: Hand, upcard: int, comp: tuple[int, ...],
                 can_double: bool, can_split: bool,
                 can_surrender: bool) -> list[tuple[float, Action]]:
        """Same contract as CompositionDependentStrategy.evaluate."""
        self._composition[:] = comp
        cards = hand.cards
        self._library.cd_evaluate(
            self._engine, self._composition,
            sum(cards), 1 if 1 in cards else 0, upcard, cards[0],
            int(can_double), int(can_split and hand.can_split),
            int(can_surrender), self._evs)
        return [(ev, action) for ev, action in zip(self._evs, _NATIVE_ACTIONS)
                if ev == ev]  # NaN marks an action that was not legal

    def __del__(self) -> None:
        engine = getattr(self, "_engine", None)
        if engine is not None:
            self._library.cd_free(engine)


# Importable at module scope so worker processes can unpickle them by reference.
def basic_strategy_factory(rules: RuleSet) -> BasicStrategy:
    return BasicStrategy()


def composition_strategy_factory(rules: RuleSet) -> PlayStrategy:
    """Prefer the C++ solver; fall back to Python when it was not built."""
    try:
        return NativeCompositionStrategy(rules)
    except (OSError, AttributeError):
        return CompositionDependentStrategy(DealerSolver(rules), rules)
