import unittest

from .hybrid_core import Decision
from .hybrid_rc_adapter import FakeTelloBackend, RC_BY_COMMAND, SafeRCAdapter


def decision(command, applied=True, state="AIRBORNE"):
    return Decision(command, applied, state, "test", 0.0, "test")


class SafeRCAdapterTests(unittest.TestCase):
    def ready(self, battery=100):
        backend = FakeTelloBackend(battery)
        adapter = SafeRCAdapter(backend)
        adapter.connect(0.0)
        adapter.request_arm(0.1)
        adapter.confirm_arm(0.2)
        return backend, adapter

    def test_start_blocked_without_arm(self):
        backend = FakeTelloBackend()
        adapter = SafeRCAdapter(backend)
        adapter.connect()
        result = adapter.handle(decision("START"), 1.0)
        self.assertFalse(result.sent)
        self.assertNotIn(("takeoff",), backend.calls)

    def test_low_battery_cannot_arm(self):
        backend, adapter = self.ready(19)
        self.assertFalse(adapter.armed)
        self.assertFalse(adapter.handle(decision("START"), 1.0).sent)

    def test_takeoff_sends_initial_hover(self):
        backend, adapter = self.ready()
        result = adapter.handle(decision("START"), 1.0)
        self.assertTrue(result.sent)
        self.assertEqual(backend.calls[-2:], [("takeoff",), ("rc", 0, 0, 0, 0)])

    def test_all_rc_mappings(self):
        for command, expected in RC_BY_COMMAND.items():
            with self.subTest(command=command):
                backend, adapter = self.ready()
                adapter.handle(decision("START"), 1.0)
                adapter.handle(decision(command), 2.0)
                self.assertEqual(backend.calls[-1], ("rc", *expected))

    def test_rate_limit(self):
        backend, adapter = self.ready()
        adapter.handle(decision("START"), 1.0)
        first = adapter.handle(decision("FORWARD"), 2.0)
        second = adapter.handle(decision("FORWARD"), 2.05)
        self.assertTrue(first.sent)
        self.assertFalse(second.sent)
        self.assertEqual(second.reason, "RATE_LIMIT")

    def test_unconfirmed_motion_is_not_sent(self):
        backend, adapter = self.ready()
        adapter.handle(decision("START"), 1.0)
        result = adapter.handle(decision("RIGHT", applied=False), 2.0)
        self.assertFalse(result.sent)
        self.assertEqual(result.reason, "UNCONFIRMED_DECISION")

    def test_land_sequence_is_hover_then_land(self):
        backend, adapter = self.ready()
        adapter.handle(decision("START"), 1.0)
        adapter.handle(decision("LAND"), 3.0)
        self.assertEqual(backend.calls[-2:], [("rc", 0, 0, 0, 0), ("land",)])

    def test_watchdog_lands(self):
        backend, adapter = self.ready()
        adapter.handle(decision("START"), 1.0)
        adapter.beat(1.0)
        result = adapter.check_safety(2.6)
        self.assertEqual(result.reason, "WATCHDOG_LAND")
        self.assertFalse(adapter.airborne)

    def test_max_flight_time_lands(self):
        backend, adapter = self.ready()
        adapter.handle(decision("START"), 1.0)
        adapter.beat(121.1)
        result = adapter.check_safety(121.1)
        self.assertEqual(result.reason, "MAX_FLIGHT_LAND")

    def test_close_lands_then_ends(self):
        backend, adapter = self.ready()
        adapter.handle(decision("START"), 1.0)
        adapter.close(2.0)
        self.assertEqual(backend.calls[-3:], [("rc", 0, 0, 0, 0), ("land",), ("end",)])


if __name__ == "__main__":
    unittest.main()
