"""Player or dealer hand."""


class Hand:
    """A hand of ranks, with soft-ace aware totalling."""

    def __init__(self, cards: list[int] | None = None) -> None:
        self.cards: list[int] = list(cards) if cards else []

    def add(self, rank: int) -> None:
        self.cards.append(rank)

    @property
    def total(self) -> int:
        hard = sum(self.cards)
        if 1 in self.cards and hard + 10 <= 21:
            return hard + 10
        return hard

    @property
    def is_soft(self) -> bool:
        return 1 in self.cards and sum(self.cards) + 10 <= 21

    @property
    def is_blackjack(self) -> bool:
        return len(self.cards) == 2 and self.total == 21

    @property
    def is_bust(self) -> bool:
        return self.total > 21

    @property
    def can_split(self) -> bool:
        return len(self.cards) == 2 and self.cards[0] == self.cards[1]

    def __repr__(self) -> str:
        return f"Hand({self.cards})"
