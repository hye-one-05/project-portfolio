import unittest

from accuracy_upgrade_lab.adaptive_runtime import AdaptiveInferenceScheduler


class AdaptiveRuntimeTests(unittest.TestCase):
    def test_accurate_processes_every_frame(self):
        scheduler = AdaptiveInferenceScheduler()
        self.assertEqual([scheduler.should_infer() for _ in range(4)], [True] * 4)

    def test_sustained_load_downgrades_and_balanced_skips_alternately(self):
        scheduler = AdaptiveInferenceScheduler(downgrade_samples=3, window_size=20)
        changed = False
        for _ in range(25):
            changed = scheduler.observe_latency(45.0) or changed
        self.assertTrue(changed)
        self.assertEqual(scheduler.profile.name, "BALANCED")
        self.assertEqual([scheduler.should_infer() for _ in range(4)], [True, False, True, False])

    def test_short_spike_does_not_switch(self):
        scheduler = AdaptiveInferenceScheduler(downgrade_samples=5, window_size=20)
        for _ in range(20):
            scheduler.observe_latency(10.0)
        for _ in range(4):
            scheduler.observe_latency(60.0)
        self.assertEqual(scheduler.profile.name, "ACCURATE")

    def test_balanced_recovers_only_after_sustained_headroom(self):
        scheduler = AdaptiveInferenceScheduler(
            downgrade_samples=1, upgrade_samples=3, window_size=20
        )
        for _ in range(20):
            scheduler.observe_latency(50.0)
        self.assertEqual(scheduler.profile.name, "BALANCED")
        for _ in range(22):
            scheduler.observe_latency(10.0)
        self.assertEqual(scheduler.profile.name, "ACCURATE")

    def test_invalid_hysteresis_rejected(self):
        with self.assertRaises(ValueError):
            AdaptiveInferenceScheduler(downgrade_p95_ms=20, upgrade_p95_ms=20)


if __name__ == "__main__":
    unittest.main()
