import unittest

from .hybrid_core import HybridCommandEngine, Observation


def obs(t, pose="none", score=0.99, present=True, scale=0.10, horizontal=0.0, age=0.0, runner_up=0.0):
    return Observation(t, pose, score, present, scale, horizontal, age, runner_up)


class HybridCoreTests(unittest.TestCase):
    def stable(self, engine, start, pose, score=0.99, scale=0.10):
        result = None
        for index in range(7):
            result = engine.process(obs(start + index * 0.05, pose, score, scale=scale))
        return result

    def test_start_requires_vote_and_two_second_hold(self):
        engine = HybridCommandEngine()
        result = self.stable(engine, 0.0, "open_palm")
        self.assertEqual(result.command, "READY_TO_START")
        self.assertFalse(engine.airborne)
        result = engine.process(obs(2.31, "open_palm"))
        self.assertEqual(result.command, "START")
        self.assertTrue(result.applied)
        self.assertTrue(engine.airborne)

    def test_low_confidence_start_is_rejected(self):
        engine = HybridCommandEngine()
        for index in range(60):
            result = engine.process(obs(index * 0.05, "open_palm", 0.79))
        self.assertFalse(engine.airborne)
        self.assertEqual(result.command, "NONE")

    def test_land_requires_vote_and_hold(self):
        engine = HybridCommandEngine()
        engine.airborne = True
        result = self.stable(engine, 0.0, "closed_fist")
        self.assertEqual(result.command, "READY_TO_LAND")
        result = engine.process(obs(2.31, "closed_fist"))
        self.assertEqual(result.command, "LAND")
        self.assertFalse(engine.airborne)

    def test_one_bad_frame_does_not_break_five_of_seven_vote(self):
        engine = HybridCommandEngine()
        engine.airborne = True
        poses = ["point_left", "point_left", "none", "point_left", "point_left", "point_left", "none"]
        for index, pose in enumerate(poses):
            result = engine.process(obs(index * 0.05, pose))
        self.assertEqual(result.command, "LEFT")

    def test_stale_result_cannot_issue_motion(self):
        engine = HybridCommandEngine()
        engine.airborne = True
        result = engine.process(obs(1.0, "point_right", age=250.0))
        self.assertNotEqual(result.command, "RIGHT")
        self.assertEqual(result.reason, "STALE_RESULT")

    def test_hand_loss_hovers_then_lands(self):
        engine = HybridCommandEngine()
        engine.airborne = True
        engine.process(obs(0.0, "none", present=True))
        result = engine.process(obs(0.60, present=False))
        self.assertEqual(result.command, "HOVER")
        result = engine.process(obs(5.10, present=False))
        self.assertEqual(result.command, "LAND")
        self.assertFalse(engine.airborne)

    def test_explicit_hover_releases_depth_latch(self):
        engine = HybridCommandEngine()
        engine.airborne = True
        engine.depth_latch = "FORWARD"
        result = self.stable(engine, 1.0, "open_palm")
        result = engine.process(obs(1.4, "open_palm", horizontal=0.80))
        self.assertEqual(result.command, "HOVER")
        self.assertEqual(engine.depth_latch, "HOVER")

    def test_horizontal_fist_does_not_block_land(self):
        engine = HybridCommandEngine()
        engine.airborne = True
        for index in range(7):
            result = engine.process(obs(index * 0.05, "closed_fist", horizontal=0.95))
        self.assertEqual(result.command, "READY_TO_LAND")
        result = engine.process(obs(2.31, "closed_fist", horizontal=0.95))
        self.assertEqual(result.command, "LAND")

    def test_ambiguous_top_two_scores_are_rejected(self):
        engine = HybridCommandEngine(min_class_margin=0.10)
        engine.airborne = True
        for index in range(10):
            result = engine.process(obs(index * 0.05, "point_right", score=0.80, runner_up=0.75))
        self.assertEqual(result.command, "HOVER")
        self.assertEqual(result.stable_pose, "none")

    def test_increasing_scale_enters_forward(self):
        engine = HybridCommandEngine()
        engine.airborne = True
        result = None
        for index in range(20):
            t = index * 0.05
            scale = 0.10 * (1.0 + 0.35 * t)
            result = engine.process(obs(t, "open_palm", scale=scale))
        self.assertEqual(result.command, "FORWARD")
        self.assertGreater(result.depth_velocity, 0.13)


if __name__ == "__main__":
    unittest.main()
