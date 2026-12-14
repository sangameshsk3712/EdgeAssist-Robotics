"""Observation-only telemetry; this module does not issue actuator commands."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import ipaddress
import json
import math
import socket
from typing import Literal

Gaze = Literal["left", "center", "right", "unknown"]


@dataclass(frozen=True)
class Observation:
    timestamp_ms: int
    caregiver_present: bool
    caregiver_center: tuple[float, float] | None
    gaze: Gaze

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp_ms, int) or isinstance(self.timestamp_ms, bool) or self.timestamp_ms < 0:
            raise ValueError("timestamp_ms must be a non-negative integer")
        if self.gaze not in ("left", "center", "right", "unknown"):
            raise ValueError("gaze must be left, center, right, or unknown")
        if self.caregiver_center is not None:
            if not self.caregiver_present:
                raise ValueError("caregiver_center requires caregiver_present=True")
            x, y = self.caregiver_center
            if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in (x, y)):
                raise ValueError("caregiver_center values must be finite normalized coordinates")

    def to_json(self) -> bytes:
        payload = {"type": "edgeassist.observation.v1", **asdict(self)}
        return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")


def send_loopback(
    observation: Observation,
    port: int = 5050,
    host: str = "127.0.0.1",
) -> int:
    """Send one observation datagram to an IPv4 loopback listener only."""
    try:
        destination = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError("host must be a loopback IPv4 address") from exc
    if destination.version != 4 or not destination.is_loopback:
        raise ValueError("telemetry destination must be a loopback IPv4 address")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("port must be an integer between 1 and 65535")

    packet = observation.to_json()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        return sock.sendto(packet, (str(destination), port))
