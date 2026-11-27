"""Blackjack environment modeled after Rodrigues Jr & Ottoni (2020).

State space: 18 discrete states representing the agent's hand sum in {4..21}.
Action space: 2 discrete actions — 0 (Comprar / Hit), 1 (Parar / Stand).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

ACTION_HIT = 0
ACTION_STAND = 1
ACTION_NAMES = {
    ACTION_HIT: "Comprar",
    ACTION_STAND: "Parar",
}

MIN_STATE = 4
MAX_STATE = 21
STATES = tuple(range(MIN_STATE, MAX_STATE + 1))

SUITS = ("♠", "♥", "♦", "♣")
RANKS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")


def create_deck(rng: Optional[random.Random] = None) -> list[dict[str, str]]:
    """Create and shuffle a standard 52-card deck."""
    deck = [{"rank": rank, "suit": suit} for suit in SUITS for rank in RANKS]
    if rng is not None:
        rng.shuffle(deck)
    else:
        random.shuffle(deck)
    return deck


def hand_value(cards: list[dict[str, str]]) -> int:
    """Compute the Blackjack sum of a hand with dynamic Ace valuation (11 -> 1)."""
    total = 0
    aces = 0
    for card in cards:
        rank = card["rank"]
        if rank == "A":
            total += 11
            aces += 1
        elif rank in ("J", "Q", "K"):
            total += 10
        else:
            total += int(rank)

    while total > 21 and aces > 0:
        total -= 10
        aces -= 1
    return total


@dataclass
class StepResult:
    """Outcome of a single agent action in the Blackjack environment."""

    state_before: int
    action: int
    reward: float
    next_state: Optional[int]
    done: bool
    outcome: Optional[str]  # "win" | "draw" | "loss" | None
    agent_sum: int
    dealer_sum: int
    drawn_card: Optional[dict[str, str]] = None


class BlackjackEnv:
    """RL-Blackjack environment following Rodrigues Jr & Ottoni (2020), Fig. 1."""

    def __init__(self, rng: Optional[random.Random] = None) -> None:
        self._rng = rng or random.Random()
        self.deck: list[dict[str, str]] = []
        self.agent_cards: list[dict[str, str]] = []
        self.dealer_cards: list[dict[str, str]] = []
        self.done: bool = False
        self.outcome: Optional[str] = None
        self.dealer_revealed: bool = False
        self.reset()

    def reset(self) -> int:
        """Start a new round with a freshly shuffled 52-card deck."""
        self.deck = create_deck(self._rng)
        self.agent_cards = [self._draw(), self._draw()]
        self.dealer_cards = [self._draw(), self._draw()]
        self.done = False
        self.outcome = None
        self.dealer_revealed = False
        return self.state

    def _draw(self) -> dict[str, str]:
        return self.deck.pop()

    @property
    def agent_sum(self) -> int:
        return hand_value(self.agent_cards)

    @property
    def dealer_sum(self) -> int:
        return hand_value(self.dealer_cards)

    @property
    def state(self) -> int:
        """Current RL state (agent hand sum in 4..21 while episode is active)."""
        return self.agent_sum

    def step(self, action: int) -> StepResult:
        """Execute action (0=Hit, 1=Stand) and return transition and reward."""
        if self.done:
            raise RuntimeError("Cannot step a finished episode. Call reset() first.")
        if action not in (ACTION_HIT, ACTION_STAND):
            raise ValueError(f"Invalid action: {action}")

        state_before = self.agent_sum

        if action == ACTION_HIT:
            card = self._draw()
            self.agent_cards.append(card)
            new_sum = self.agent_sum

            if new_sum > 21:
                self.done = True
                self.outcome = "loss"
                self.dealer_revealed = True
                reward = -1000.0 * abs(21 - new_sum)
                return StepResult(
                    state_before=state_before,
                    action=action,
                    reward=reward,
                    next_state=None,
                    done=True,
                    outcome=self.outcome,
                    agent_sum=new_sum,
                    dealer_sum=self.dealer_sum,
                    drawn_card=card,
                )

            return StepResult(
                state_before=state_before,
                action=action,
                reward=1000.0,
                next_state=new_sum,
                done=False,
                outcome=None,
                agent_sum=new_sum,
                dealer_sum=self.dealer_sum,
                drawn_card=card,
            )

        # ACTION_STAND: dealer plays according to Section 3.3 / Figure 1
        self.done = True
        self.dealer_revealed = True
        self.outcome = self._play_dealer_turn(state_before)

        if self.outcome in ("win", "draw"):
            reward = 1000.0
        else:
            reward = -1000.0 * abs(21 - state_before)

        return StepResult(
            state_before=state_before,
            action=action,
            reward=reward,
            next_state=None,
            done=True,
            outcome=self.outcome,
            agent_sum=state_before,
            dealer_sum=self.dealer_sum,
            drawn_card=None,
        )

    def _play_dealer_turn(self, agent_sum: int) -> str:
        """Dealer dynamics from Rodrigues Jr & Ottoni (2020), Section 3.3 & Fig. 1."""
        while True:
            d_sum = self.dealer_sum
            if agent_sum < d_sum <= 21:
                return "loss"
            if d_sum > 21:
                return "win"
            if d_sum < 17:
                self.dealer_cards.append(self._draw())
                continue
            # 17 <= d_sum <= 21: dealer stands
            if agent_sum > d_sum:
                return "win"
            if agent_sum == d_sum:
                return "draw"
            return "loss"

    def to_dict(self) -> dict:
        """Serialize visible table state for the web UI."""
        if self.dealer_revealed:
            dealer_visible = list(self.dealer_cards)
            dealer_visible_sum: Optional[int] = self.dealer_sum
        else:
            dealer_visible = [
                self.dealer_cards[0],
                {"rank": "?", "suit": "?", "hidden": True},
            ]
            dealer_visible_sum = hand_value([self.dealer_cards[0]])

        return {
            "agent_cards": list(self.agent_cards),
            "agent_sum": self.agent_sum,
            "dealer_cards": dealer_visible,
            "dealer_sum": dealer_visible_sum,
            "dealer_revealed": self.dealer_revealed,
            "done": self.done,
            "outcome": self.outcome,
        }
