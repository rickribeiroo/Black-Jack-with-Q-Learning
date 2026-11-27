"""Q-Learning agent and session manager for RL-Blackjack (Rodrigues Jr & Ottoni, 2020)."""

from __future__ import annotations

from collections import deque
import random
from typing import Deque, Optional

from blackjack_env import (
    ACTION_HIT,
    ACTION_NAMES,
    ACTION_STAND,
    BlackjackEnv,
    STATES,
)

DEFAULT_ALPHA = 0.30
DEFAULT_GAMMA = 0.15
DEFAULT_EPSILON = 0.01

PRESETS: list[dict[str, object]] = [
    {
        "id": "rodrigues2020",
        "label": "Rodrigues Jr & Ottoni (2020) — Estimado",
        "domain": "Blackjack",
        "alpha": 0.30,
        "gamma": 0.15,
        "epsilon": 0.01,
        "paper_avg": 52.7,
    },
    {
        "id": "ottoni2018",
        "label": "Ottoni et al. (2018)",
        "domain": "Caixeiro Viajante",
        "alpha": 0.7273,
        "gamma": 0.1539,
        "epsilon": 0.01,
        "paper_avg": 51.2,
    },
    {
        "id": "kakvi2009",
        "label": "Kakvi (2009)",
        "domain": "Blackjack",
        "alpha": 0.60,
        "gamma": 0.75,
        "epsilon": 0.01,
        "paper_avg": 50.6,
    },
    {
        "id": "gan2019",
        "label": "Gan et al. (2019)",
        "domain": "Blackjack",
        "alpha": 0.5475,
        "gamma": 0.9792,
        "epsilon": 0.01,
        "paper_avg": 49.7,
    },
    {
        "id": "uribe1998",
        "label": "Pérez-Uribe & Sanchez (1998)",
        "domain": "Blackjack",
        "alpha": 0.01,
        "gamma": 0.90,
        "epsilon": 0.01,
        "paper_avg": 48.7,
    },
    {
        "id": "celiberto2012",
        "label": "Celiberto Jr et al. (2012)",
        "domain": "Futebol de Robôs",
        "alpha": 0.125,
        "gamma": 0.90,
        "epsilon": 0.01,
        "paper_avg": 48.6,
    },
]


def _validate_hyperparameters(alpha: float, gamma: float, epsilon: float) -> None:
    if not (0.0 < alpha <= 1.0):
        raise ValueError("A taxa de aprendizado (α) deve estar no intervalo (0, 1].")
    if not (0.0 <= gamma <= 1.0):
        raise ValueError("O fator de desconto (γ) deve estar no intervalo [0, 1].")
    if not (0.0 <= epsilon <= 1.0):
        raise ValueError("O parâmetro ε deve estar no intervalo [0, 1].")


class QLearningAgent:
    """Tabular Q-Learning agent with 18 states (4..21) and 2 actions (Hit, Stand)."""

    def __init__(
        self,
        alpha: float = DEFAULT_ALPHA,
        gamma: float = DEFAULT_GAMMA,
        epsilon: float = DEFAULT_EPSILON,
        rng: Optional[random.Random] = None,
    ) -> None:
        _validate_hyperparameters(alpha, gamma, epsilon)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self._rng = rng or random.Random()
        self.q_table: dict[int, list[float]] = {}
        self.visit_counts: dict[int, list[int]] = {}
        self.reset()

    def reset(self) -> None:
        """Initialize all Q(s, a) = 0 as in Algorithm 1 of the paper."""
        self.q_table = {state: [0.0, 0.0] for state in STATES}
        self.visit_counts = {state: [0, 0] for state in STATES}

    def set_config(self, alpha: float, gamma: float, epsilon: float) -> None:
        _validate_hyperparameters(alpha, gamma, epsilon)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)

    def select_action(self, state: int) -> tuple[int, str]:
        """Select action via ε-greedy policy with unbiased random tie-breaking."""
        if self._rng.random() < self.epsilon:
            return self._rng.choice((ACTION_HIT, ACTION_STAND)), "exploration"

        q_hit, q_stand = self.q_table[state]
        if q_hit > q_stand:
            return ACTION_HIT, "exploitation"
        if q_stand > q_hit:
            return ACTION_STAND, "exploitation"
        return self._rng.choice((ACTION_HIT, ACTION_STAND)), "tie_break"

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: Optional[int],
    ) -> dict[str, object]:
        """Apply Eq. (1): Q(s,a) <- Q(s,a) + α [r + γ max_a' Q(s',a') - Q(s,a)]."""
        q_old = self.q_table[state][action]
        max_next_q = 0.0 if next_state is None else max(self.q_table[next_state])
        q_new = q_old + self.alpha * (reward + self.gamma * max_next_q - q_old)
        self.q_table[state][action] = q_new
        self.visit_counts[state][action] += 1

        return {
            "state": state,
            "action": action,
            "action_name": ACTION_NAMES[action],
            "reward": round(float(reward), 2),
            "next_state": next_state,
            "q_old": round(q_old, 2),
            "max_next_q": round(max_next_q, 2),
            "q_new": round(q_new, 2),
            "delta": round(q_new - q_old, 2),
            "alpha": self.alpha,
            "gamma": self.gamma,
        }


class RLBlackjackSession:
    """Stateful training & visualization session combining BlackjackEnv and QLearningAgent."""

    def __init__(
        self,
        alpha: float = DEFAULT_ALPHA,
        gamma: float = DEFAULT_GAMMA,
        epsilon: float = DEFAULT_EPSILON,
        seed: Optional[int] = None,
    ) -> None:
        self._rng = random.Random(seed)
        self.agent = QLearningAgent(
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon,
            rng=self._rng,
        )
        self.env = BlackjackEnv(rng=self._rng)
        self.episodes: int = 0
        self.total_steps: int = 0
        self.wins: int = 0
        self.draws: int = 0
        self.losses: int = 0
        self.last_update: Optional[dict[str, object]] = None
        self.recent_steps: Deque[dict[str, object]] = deque(maxlen=15)
        self._history: list[dict[str, object]] = []
        self.last_epochs_result: Optional[dict[str, object]] = None

    def set_config(self, alpha: float, gamma: float, epsilon: float) -> dict[str, object]:
        self.agent.set_config(alpha=alpha, gamma=gamma, epsilon=epsilon)
        return self.snapshot()

    def reset(self) -> dict[str, object]:
        self.agent.reset()
        self.env.reset()
        self.episodes = 0
        self.total_steps = 0
        self.wins = 0
        self.draws = 0
        self.losses = 0
        self.last_update = None
        self.recent_steps.clear()
        self._history.clear()
        return self.snapshot()

    def _step_internal(self, record_trace: bool = True) -> dict[str, object]:
        if self.env.done:
            self.env.reset()

        state = self.env.state
        action, selection_mode = self.agent.select_action(state)
        result = self.env.step(action)
        update = self.agent.update(
            state=result.state_before,
            action=result.action,
            reward=result.reward,
            next_state=result.next_state,
        )

        self.total_steps += 1
        if result.done:
            self.episodes += 1
            if result.outcome == "win":
                self.wins += 1
            elif result.outcome == "draw":
                self.draws += 1
            else:
                self.losses += 1

            win_draw = self.wins + self.draws
            self._history.append(
                {
                    "episode": self.episodes,
                    "win_draw_rate": round((win_draw / self.episodes) * 100.0, 2),
                    "wins": self.wins,
                    "draws": self.draws,
                    "losses": self.losses,
                }
            )

        update["step"] = self.total_steps
        update["episode"] = self.episodes if result.done else self.episodes + 1
        update["done"] = result.done
        update["outcome"] = result.outcome
        update["selection_mode"] = selection_mode
        update["agent_sum"] = result.agent_sum
        update["dealer_sum"] = result.dealer_sum
        update["drawn_card"] = result.drawn_card

        self.last_update = update
        if record_trace:
            self.recent_steps.appendleft(update)
        return update

    def step(self) -> dict[str, object]:
        """Run a single decision step and return the updated snapshot."""
        self._step_internal(record_trace=True)
        return self.snapshot()

    def _run_episode_internal(self, record_trace: bool = True) -> None:
        if self.env.done:
            self.env.reset()
        while not self.env.done:
            self._step_internal(record_trace=record_trace)

    def run_episode(self) -> dict[str, object]:
        """Run a full Blackjack round to completion."""
        self._run_episode_internal(record_trace=True)
        return self.snapshot()

    def train(self, episodes: int) -> dict[str, object]:
        """Train continuously for N episodes without resetting Q."""
        if not (1 <= episodes <= 50000):
            raise ValueError("O número de episódios deve estar entre 1 e 50.000.")
        for idx in range(episodes):
            record_trace = idx >= episodes - 15
            self._run_episode_internal(record_trace=record_trace)
        return self.snapshot()

    def run_epochs(
        self,
        num_epochs: int = 10,
        episodes_per_epoch: int = 100,
    ) -> dict[str, object]:
        """Reproduce the paper's epoch protocol (Sec. 4.1 & 5.3): reset Q each epoch."""
        if not (1 <= num_epochs <= 100):
            raise ValueError("O número de épocas deve estar entre 1 e 100.")
        if not (1 <= episodes_per_epoch <= 5000):
            raise ValueError("O número de episódios por época deve estar entre 1 e 5.000.")

        epochs_data: list[dict[str, object]] = []
        for epoch_idx in range(1, num_epochs + 1):
            epoch_seed = self._rng.randrange(1 << 30)
            runner = RLBlackjackSession(
                alpha=self.agent.alpha,
                gamma=self.agent.gamma,
                epsilon=self.agent.epsilon,
                seed=epoch_seed,
            )
            for _ in range(episodes_per_epoch):
                runner._run_episode_internal(record_trace=False)

            win_draw = runner.wins + runner.draws
            epochs_data.append(
                {
                    "epoch": epoch_idx,
                    "wins": runner.wins,
                    "draws": runner.draws,
                    "losses": runner.losses,
                    "win_draw": win_draw,
                    "win_draw_rate": round((win_draw / episodes_per_epoch) * 100.0, 2),
                }
            )

        win_draws = [int(ep["win_draw"]) for ep in epochs_data]
        avg_win_draw = sum(win_draws) / num_epochs
        result = {
            "num_epochs": num_epochs,
            "episodes_per_epoch": episodes_per_epoch,
            "alpha": self.agent.alpha,
            "gamma": self.agent.gamma,
            "epsilon": self.agent.epsilon,
            "avg_win_draw": round(avg_win_draw, 2),
            "avg_win_draw_rate": round((avg_win_draw / episodes_per_epoch) * 100.0, 2),
            "max_win_draw": max(win_draws),
            "min_win_draw": min(win_draws),
            "epochs": epochs_data,
        }
        self.last_epochs_result = result
        return result

    def _sampled_history(self, max_points: int = 120) -> list[dict[str, object]]:
        total = len(self._history)
        if total <= max_points:
            return list(self._history)
        stride = (total - 1) / (max_points - 1)
        indices = sorted({round(i * stride) for i in range(max_points)})
        return [self._history[i] for i in indices]

    def snapshot(self) -> dict[str, object]:
        """Serialize complete session state for the web interface."""
        all_values: list[float] = []
        q_rows: list[dict[str, object]] = []
        for state in STATES:
            q_hit, q_stand = self.agent.q_table[state]
            v_hit, v_stand = self.agent.visit_counts[state]
            all_values.extend((q_hit, q_stand))
            if q_hit > q_stand:
                policy = "Comprar"
            elif q_stand > q_hit:
                policy = "Parar"
            else:
                policy = "Indefinido"
            q_rows.append(
                {
                    "state": state,
                    "q_hit": round(q_hit, 2),
                    "q_stand": round(q_stand, 2),
                    "policy": policy,
                    "visits_hit": v_hit,
                    "visits_stand": v_stand,
                }
            )

        win_draw = self.wins + self.draws
        win_draw_rate = round((win_draw / self.episodes) * 100.0, 2) if self.episodes else 0.0
        table_data = self.env.to_dict()
        table_data["current_state"] = None if self.env.done else self.env.state

        return {
            "config": {
                "alpha": self.agent.alpha,
                "gamma": self.agent.gamma,
                "epsilon": self.agent.epsilon,
            },
            "presets": PRESETS,
            "table": table_data,
            "q_table": q_rows,
            "q_bounds": {
                "min": round(min(all_values), 2) if all_values else 0.0,
                "max": round(max(all_values), 2) if all_values else 0.0,
            },
            "stats": {
                "episodes": self.episodes,
                "total_steps": self.total_steps,
                "wins": self.wins,
                "draws": self.draws,
                "losses": self.losses,
                "win_draw": win_draw,
                "win_draw_rate": win_draw_rate,
            },
            "last_update": self.last_update,
            "recent_steps": list(self.recent_steps),
            "history": self._sampled_history(),
            "last_epochs_result": self.last_epochs_result,
        }
