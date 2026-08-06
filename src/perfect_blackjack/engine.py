"""Round and shoe engine: deals, applies the strategy, settles against bankroll."""

from dataclasses import dataclass

from .betting import BettingStrategy
from .cards import Shoe
from .hand import Hand
from .rules import RuleSet
from .strategy_play import Action, PlayStrategy


@dataclass
class RoundResult:
    net: float
    wagered: float
    hands_played: int


@dataclass
class ShoeResult:
    net: float
    rounds: int
    hands: int
    wagered: float
    bankroll: float


class BlackjackEngine:
    """Plays rounds and whole shoes, resolving payouts against a bankroll."""

    def __init__(self, rules: RuleSet, play_strategy: PlayStrategy) -> None:
        self.rules = rules
        self.play_strategy = play_strategy
        # Funds available to back extra stakes (doubles, splits) in the current
        # round. play_shoe sets it per round; unbounded when a round is played
        # standalone.
        self._available = float("inf")

    def play_round(self, shoe: Shoe, bet: float) -> RoundResult:
        rules = self.rules
        player = Hand([shoe.deal()])
        upcard = shoe.deal()
        player.add(shoe.deal())
        hole = shoe.deal()
        dealer = Hand([upcard, hole])

        if player.is_blackjack or dealer.is_blackjack:
            if player.is_blackjack and dealer.is_blackjack:
                net = 0.0
            elif player.is_blackjack:
                net = bet * rules.blackjack_payout
            else:
                net = -bet
            return RoundResult(net=net, wagered=bet, hands_played=1)

        hands = [player]
        stakes = [bet]
        from_split = [False]
        done = [False]
        surrendered = [False]
        splits = 0
        spare = self._available - bet

        i = 0
        while i < len(hands):
            hand = hands[i]
            while not done[i]:
                first_two = len(hand.cards) == 2
                can_double = (
                    first_two
                    and (rules.double_any_two or hand.total in (9, 10, 11))
                    and (rules.double_after_split or not from_split[i])
                    and spare >= stakes[i]
                )
                can_split = (
                    first_two and hand.can_split
                    and splits < rules.max_splits and spare >= stakes[i]
                )
                can_surrender = rules.surrender and first_two and not from_split[i]

                # The hole card is face down, so it stays in the pool the
                # strategy reasons over — the solver draws it itself.
                comp = shoe.composition()
                comp = comp[:hole - 1] + (comp[hole - 1] + 1,) + comp[hole:]

                action = self.play_strategy.decide(
                    hand, upcard, comp, rules,
                    can_double, can_split, can_surrender)

                if action is Action.STAND:
                    break
                if action is Action.SURRENDER:
                    surrendered[i] = True
                    break
                if action is Action.DOUBLE:
                    spare -= stakes[i]
                    stakes[i] *= 2
                    hand.add(shoe.deal())
                    break
                if action is Action.SPLIT:
                    splits += 1
                    spare -= stakes[i]
                    sibling = Hand([hand.cards.pop()])
                    hand.add(shoe.deal())
                    sibling.add(shoe.deal())
                    hands.insert(i + 1, sibling)
                    stakes.insert(i + 1, stakes[i])
                    from_split.insert(i + 1, True)
                    surrendered.insert(i + 1, False)
                    from_split[i] = True
                    # Split aces receive exactly one card and are then closed out.
                    aces = hand.cards[0] == 1
                    done.insert(i + 1, aces)
                    if aces:
                        break
                    continue

                hand.add(shoe.deal())
                if hand.is_bust or hand.total == 21:
                    break
            i += 1

        live = [n for n, h in enumerate(hands)
                if not h.is_bust and not surrendered[n]]
        if live:
            while dealer.total < 17 or (
                    dealer.total == 17 and dealer.is_soft
                    and rules.dealer_hits_soft_17):
                dealer.add(shoe.deal())

        net = 0.0
        for n, hand in enumerate(hands):
            stake = stakes[n]
            if surrendered[n]:
                net -= stake / 2
            elif hand.is_bust:
                net -= stake
            elif dealer.is_bust or hand.total > dealer.total:
                net += stake
            elif hand.total < dealer.total:
                net -= stake

        return RoundResult(net=net, wagered=sum(stakes), hands_played=len(hands))

    def play_shoe(self, shoe: Shoe, betting: BettingStrategy,
                  bankroll: float) -> ShoeResult:
        shoe.shuffle()
        start = bankroll
        rounds = hands = 0
        wagered = 0.0

        while not shoe.needs_shuffle and bankroll >= self.rules.table_min:
            bet = betting.bet(shoe.true_count, bankroll)
            if bet <= 0.0:
                break
            self._available = bankroll
            result = self.play_round(shoe, bet)
            bankroll += result.net
            wagered += result.wagered
            hands += result.hands_played
            rounds += 1

        return ShoeResult(net=bankroll - start, rounds=rounds, hands=hands,
                          wagered=wagered, bankroll=bankroll)
