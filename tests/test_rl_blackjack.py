"""Unit tests for RL-Blackjack environment, Q-Learning agent, and HTTP API."""

from __future__ import annotations

import json
import random
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from blackjack_env import (
    ACTION_HIT,
    ACTION_STAND,
    STATES,
    BlackjackEnv,
    hand_value,
)
from q_learning import QLearningAgent, RLBlackjackSession
from server import create_server


def card(rank: str, suit: str = "♠") -> dict[str, str]:
    return {"rank": rank, "suit": suit}


class TestBlackjackEnv(unittest.TestCase):
    def test_hand_value_dynamic_aces(self) -> None:
        # Examples explicitly cited in Rodrigues Jr & Ottoni (2020), Section 3.1
        self.assertEqual(hand_value([card("A"), card("A")]), 12)
        self.assertEqual(hand_value([card("A"), card("5")]), 16)
        self.assertEqual(hand_value([card("A"), card("5"), card("7")]), 13)
        self.assertEqual(hand_value([card("2"), card("2")]), 4)
        self.assertEqual(hand_value([card("A"), card("K")]), 21)
        self.assertEqual(hand_value([card("A"), card("A"), card("A"), card("9")]), 12)
        self.assertEqual(hand_value([card("J"), card("Q"), card("5")]), 25)

    def test_reset_produces_valid_state_and_unique_deck(self) -> None:
        rng = random.Random(42)
        env = BlackjackEnv(rng=rng)
        for _ in range(200):
            s = env.reset()
            self.assertIn(s, STATES)
            self.assertEqual(len(env.agent_cards), 2)
            self.assertEqual(len(env.dealer_cards), 2)
            self.assertEqual(len(env.deck), 48)
            all_cards = env.agent_cards + env.dealer_cards + env.deck
            self.assertEqual(len({(c["rank"], c["suit"]) for c in all_cards}), 52)

    def test_hit_safe_and_bust_rewards(self) -> None:
        env = BlackjackEnv(rng=random.Random(1))
        env.agent_cards = [card("7"), card("5")]  # 12
        env.dealer_cards = [card("10"), card("6")]
        env.deck = [card("10"), card("6")]  # pop() returns 6 first, then 10

        res1 = env.step(ACTION_HIT)
        self.assertFalse(res1.done)
        self.assertEqual(res1.state_before, 12)
        self.assertEqual(res1.next_state, 18)
        self.assertEqual(res1.reward, 1000.0)

        res2 = env.step(ACTION_HIT)  # 18 + 10 = 28 -> bust
        self.assertTrue(res2.done)
        self.assertEqual(res2.outcome, "loss")
        self.assertIsNone(res2.next_state)
        self.assertEqual(res2.reward, -7000.0)  # -1000 * |21 - 28|

    def test_stand_loss_penalty_matches_paper_example(self) -> None:
        # Paper Sec 3.2: stop with sum=15 and lose -> R = -6000
        env = BlackjackEnv(rng=random.Random(2))
        env.agent_cards = [card("10"), card("5")]  # 15
        env.dealer_cards = [card("10"), card("8")]  # 18
        res = env.step(ACTION_STAND)
        self.assertTrue(res.done)
        self.assertEqual(res.outcome, "loss")
        self.assertEqual(res.reward, -6000.0)

    def test_dealer_stops_immediately_when_beating_agent_under_17(self) -> None:
        # Paper Sec 3.3 / Fig. 1: if agent_sum < dealer_sum <= 21, agent loses immediately
        env = BlackjackEnv(rng=random.Random(3))
        env.agent_cards = [card("7"), card("5")]  # 12
        env.dealer_cards = [card("10"), card("5")]  # 15 (> 12 and <= 21)
        env.deck = [card("10")]  # Would bust dealer if it drew
        res = env.step(ACTION_STAND)
        self.assertTrue(res.done)
        self.assertEqual(res.outcome, "loss")
        self.assertEqual(len(env.dealer_cards), 2)
        self.assertEqual(res.reward, -9000.0)

    def test_stand_draw_and_dealer_bust_give_positive_reward(self) -> None:
        env = BlackjackEnv(rng=random.Random(4))
        env.agent_cards = [card("10"), card("8")]  # 18
        env.dealer_cards = [card("10"), card("8")]  # 18
        res_draw = env.step(ACTION_STAND)
        self.assertEqual(res_draw.outcome, "draw")
        self.assertEqual(res_draw.reward, 1000.0)

        env.reset()
        env.agent_cards = [card("10"), card("8")]  # 18
        env.dealer_cards = [card("10"), card("6")]  # 16 -> must draw
        env.deck = [card("9")]  # 25 -> bust
        res_win = env.step(ACTION_STAND)
        self.assertEqual(res_win.outcome, "win")
        self.assertEqual(res_win.reward, 1000.0)


class TestQLearningAgent(unittest.TestCase):
    def test_q_table_dimensions_and_update_equation(self) -> None:
        agent = QLearningAgent(alpha=0.30, gamma=0.15, epsilon=0.01, rng=random.Random(7))
        self.assertEqual(len(agent.q_table), 18)
        self.assertEqual(list(agent.q_table.keys()), list(range(4, 22)))

        # Seed next state Q-value to verify non-terminal Eq. (1)
        agent.q_table[16] = [200.0, 500.0]
        upd = agent.update(state=12, action=ACTION_HIT, reward=1000.0, next_state=16)
        # Q(12, 0) = 0 + 0.30 * [1000 + 0.15 * 500 - 0] = 322.5
        self.assertAlmostEqual(agent.q_table[12][ACTION_HIT], 322.5, places=6)
        self.assertAlmostEqual(upd["delta"], 322.5, places=6)

        # Terminal transition: max_next_q = 0
        upd_term = agent.update(state=15, action=ACTION_STAND, reward=-6000.0, next_state=None)
        # Q(15, 1) = 0 + 0.30 * [-6000 + 0 - 0] = -1800.0
        self.assertAlmostEqual(agent.q_table[15][ACTION_STAND], -1800.0, places=6)
        self.assertEqual(upd_term["max_next_q"], 0.0)

    def test_epoch_simulation_reproduces_paper_range(self) -> None:
        session = RLBlackjackSession(seed=12345)
        result = session.run_epochs(num_epochs=10, episodes_per_epoch=100)
        self.assertEqual(len(result["epochs"]), 10)
        # Paper Table 5 reports ~52.7/100 avg win+draw; allow stochastic margin
        self.assertGreaterEqual(result["avg_win_draw"], 40.0)
        self.assertLessEqual(result["avg_win_draw"], 65.0)


class TestHTTPServer(unittest.TestCase):
    def setUp(self) -> None:
        self.session = RLBlackjackSession(seed=99)
        self.server = create_server(host="127.0.0.1", port=0, session=self.session)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(self, path: str, method: str = "GET", payload: dict | None = None) -> dict:
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(url, data=data, headers=headers, method=method)
        with urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_api_lifecycle(self) -> None:
        state = self._request("/api/state")
        self.assertEqual(len(state["q_table"]), 18)
        self.assertEqual(state["stats"]["episodes"], 0)

        stepped = self._request("/api/step", method="POST", payload={})
        self.assertIsNotNone(stepped["last_update"])
        self.assertGreaterEqual(stepped["stats"]["total_steps"], 1)

        ep = self._request("/api/episode", method="POST", payload={})
        self.assertGreaterEqual(ep["stats"]["episodes"], 1)

        trained = self._request("/api/train", method="POST", payload={"episodes": 50})
        self.assertGreaterEqual(trained["stats"]["episodes"], 51)

        epochs = self._request(
            "/api/epochs",
            method="POST",
            payload={"epochs": 10, "episodes_per_epoch": 50},
        )
        self.assertEqual(len(epochs["last_epochs_result"]["epochs"]), 10)

        cfg = self._request(
            "/api/config",
            method="POST",
            payload={"alpha": 0.45, "gamma": 0.30, "epsilon": 0.05},
        )
        self.assertEqual(cfg["config"]["alpha"], 0.45)

        reset = self._request("/api/reset", method="POST", payload={})
        self.assertEqual(reset["stats"]["episodes"], 0)
        self.assertTrue(all(r["q_hit"] == 0 and r["q_stand"] == 0 for r in reset["q_table"]))

    def test_invalid_config_returns_400(self) -> None:
        with self.assertRaises(HTTPError) as ctx:
            self._request(
                "/api/config",
                method="POST",
                payload={"alpha": 0.0, "gamma": 0.15, "epsilon": 0.01},
            )
        self.assertEqual(ctx.exception.code, 400)

    def test_static_assets_served(self) -> None:
        for path, expected_snippet in (
            ("/", "RL-Blackjack"),
            ("/styles.css", ".q-table"),
            ("/app.js", "/api/step"),
        ):
            url = f"http://127.0.0.1:{self.port}{path}"
            with urlopen(url, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                text = resp.read().decode("utf-8")
                self.assertIn(expected_snippet, text)

    def test_static_assets_served(self) -> None:
        for asset in ("/", "/styles.css", "/app.js"):
            with urlopen(f"http://127.0.0.1:{self.port}{asset}", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertGreater(len(resp.read()), 100)


if __name__ == "__main__":
    unittest.main()
