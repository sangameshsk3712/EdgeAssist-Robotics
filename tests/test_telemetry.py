import json
import unittest
from unittest.mock import patch

from edgeassist.telemetry import Observation, send_loopback


class ObservationTests(unittest.TestCase):
    def test_json_is_observation_only(self):
        observation = Observation(1_000, True, (0.5, 0.4), "center")
        payload = json.loads(observation.to_json())
        self.assertEqual(payload["type"], "edgeassist.observation.v1")
        self.assertNotIn("command", payload)
        self.assertNotIn("actuator", payload)

    def test_rejects_invalid_coordinates(self):
        with self.assertRaises(ValueError):
            Observation(1_000, True, (1.1, 0.4), "center")

    def test_rejects_fractional_timestamp(self):
        with self.assertRaises(ValueError):
            Observation(1.5, False, None, "unknown")

    def test_rejects_non_loopback_destination(self):
        with self.assertRaises(ValueError):
            send_loopback(Observation(1_000, False, None, "unknown"), host="192.0.2.1")

    @patch("edgeassist.telemetry.socket.socket")
    def test_sends_observation_to_loopback(self, socket_factory):
        socket_instance = socket_factory.return_value.__enter__.return_value
        socket_instance.sendto.return_value = 48
        result = send_loopback(Observation(1_000, False, None, "unknown"))
        self.assertEqual(result, 48)
        self.assertEqual(socket_instance.sendto.call_args.args[1], ("127.0.0.1", 5050))


if __name__ == "__main__":
    unittest.main()
