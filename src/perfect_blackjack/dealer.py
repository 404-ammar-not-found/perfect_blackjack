"""Exact dealer final-total distribution by recursion over the remaining shoe."""

from .rules import RuleSet

DEALER_OUTCOMES = ("17", "18", "19", "20", "21", "bust")

# Keys carry the whole remaining composition, so they almost never recur once
# the next card is dealt: the memo pays inside a decision and turns into dead
# weight across rounds. Dropping it wholesale when it grows past this keeps
# memory flat and lookups fast.
MEMO_LIMIT = 200_000


class DealerSolver:
    """Memoised exact P(dealer final total) for a given upcard and composition."""

    def __init__(self, rules: RuleSet) -> None:
        self.rules = rules
        self._memo: dict[tuple[int, bool, tuple[int, ...]], tuple[float, ...]] = {}

    def distribution(self, upcard: int, comp: tuple[int, ...],
                     exclude_blackjack: bool = True) -> tuple[float, ...]:
        hard = upcard
        soft = upcard == 1
        natural_partner = 10 if upcard == 1 else (1 if upcard == 10 else 0)

        if not (exclude_blackjack and natural_partner):
            return self._resolve(hard, soft, comp)

        # Condition on "no dealer natural": drop the hole card that would make one
        # and renormalise over the ranks that remain possible.
        total = sum(comp) - comp[natural_partner - 1]
        if total <= 0:
            return self._resolve(hard, soft, comp)

        acc = [0.0] * 6
        for rank in range(1, 11):
            count = comp[rank - 1]
            if not count or rank == natural_partner:
                continue
            weight = count / total
            child = comp[:rank - 1] + (count - 1,) + comp[rank:]
            for i, p in enumerate(self._step(hard, soft, rank, child)):
                acc[i] += weight * p
        return tuple(acc)

    def _step(self, hard: int, soft: bool, rank: int,
              comp: tuple[int, ...]) -> tuple[float, ...]:
        return self._resolve(hard + rank, soft or rank == 1, comp)

    def _resolve(self, hard: int, soft: bool,
                 comp: tuple[int, ...]) -> tuple[float, ...]:
        usable_ace = soft and hard + 10 <= 21
        total = hard + 10 if usable_ace else hard

        if total > 21:
            return (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        stands_here = total > 17 or (
            total == 17
            and not (usable_ace and self.rules.dealer_hits_soft_17))
        if stands_here:
            out = [0.0] * 6
            out[total - 17] = 1.0
            return tuple(out)

        key = (hard, soft, comp)
        cached = self._memo.get(key)
        if cached is not None:
            return cached

        remaining = sum(comp)
        if remaining == 0:
            result = (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        else:
            acc = [0.0] * 6
            for rank in range(1, 11):
                count = comp[rank - 1]
                if not count:
                    continue
                weight = count / remaining
                child = comp[:rank - 1] + (count - 1,) + comp[rank:]
                for i, p in enumerate(self._step(hard, soft, rank, child)):
                    acc[i] += weight * p
            result = tuple(acc)

        if len(self._memo) >= MEMO_LIMIT:
            self._memo.clear()
        self._memo[key] = result
        return result
