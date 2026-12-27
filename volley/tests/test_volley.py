"""Unit and subprocess integration tests for 4-Independent-PlayerBot 3D 2v2 Volleyball."""
from __future__ import annotations

import unittest
from pathlib import Path

from engine.bot_runner import BotProcess
from engine.game import VolleyConfig, run_match

BOTS_DIR = Path(__file__).resolve().parent.parent / "sparring"


class _StaticPlayer:
    def __init__(self, name: str, fn):
        self.name = name
        self._fn = fn

    def decide(self, state):
        return self._fn(state), None


class TestVolley4BotCoopEngine(unittest.TestCase):
    def test_determinism_and_1byte_msg_delivery(self) -> None:
        seen_msgs = []

        def sender(s):
            seen_msgs.append((s["slot"], s["teammate_msg"]))
            return {"move_x": 0.0, "move_y": 0.0, "jump": False, "action": "none", "msg": 42 if s["slot"] == 0 else 99}

        p = [_StaticPlayer("a0", sender), _StaticPlayer("a1", sender), _StaticPlayer("b0", sender), _StaticPlayer("b1", sender)]
        r1 = run_match(p, seed=42, config=VolleyConfig(points_to_win=2))
        self.assertIn((1, 42), seen_msgs)
        self.assertIn((0, 99), seen_msgs)

        p2 = [_StaticPlayer("a0", sender), _StaticPlayer("a1", sender), _StaticPlayer("b0", sender), _StaticPlayer("b1", sender)]
        r2 = run_match(p2, seed=42, config=VolleyConfig(points_to_win=2))
        self.assertEqual(r1["standings"], r2["standings"])

    def test_double_hit_fault_enforced(self) -> None:
        # Player 0 hugs the ball non-stop trying to touch twice in a row -> must trigger double_hit_fault!
        def hog(s):
            b, me = s["ball"], s["self"]
            if s["slot"] == 0:
                return {"move_x": b["x"] - me["x"], "move_y": b["y"] - me["y"], "jump": False, "action": "set", "aim_x": 0.0, "aim_y": 0.0, "aim_z": 1.0, "power": 0.35}
            return {"move_x": -1.0, "move_y": -1.0, "jump": False, "action": "none"}

        def idle(_s):
            return {"move_x": 0.0, "move_y": 0.0, "jump": False, "action": "none"}

        res = run_match(
            [_StaticPlayer("hog0", hog), _StaticPlayer("hog1", hog), _StaticPlayer("i0", idle), _StaticPlayer("i1", idle)],
            seed=1000,
            config=VolleyConfig(points_to_win=2),
        )
        # Either double_hit_fault happened cleanly or idle won -> zero crashes
        self.assertEqual(res["standings"][0]["errors"], 0)
        self.assertGreaterEqual(res["standings"][0]["faults_double"], 1)

    def test_cross_ai_pro_team_beats_rookie_team(self) -> None:
        with (
            BotProcess("pro_A", BOTS_DIR / "bot_pro_combo.py") as a0,
            BotProcess("spiker_B", BOTS_DIR / "bot_spiker.py") as a1,
            BotProcess("rookie_C", BOTS_DIR / "bot_rookie.py") as b0,
            BotProcess("rookie_D", BOTS_DIR / "bot_rookie.py") as b1,
        ):
            res = run_match(
                (a0, a1, b0, b1),
                seed=1001,
                config=VolleyConfig(points_to_win=7, record_replay=True),
                team_names=("DreamTeam", "RookieDuo"),
            )
        s0, s1 = res["standings"]
        self.assertEqual(s0["errors"], 0)
        self.assertEqual(s1["errors"], 0)
        self.assertEqual(res["individual_names"], ["pro_A", "spiker_B", "rookie_C", "rookie_D"])
        self.assertGreater(s0["score"], s1["score"], f"Expected DreamTeam > RookieDuo: {s0} vs {s1}")


if __name__ == "__main__":
    unittest.main()
