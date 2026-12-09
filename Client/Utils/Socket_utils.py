"""Framed TCP control messages and fragmented UDP data messages."""
from __future__ import annotations

import base64
import json
import socket
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


def encode_control(message: dict[str, Any]) -> bytes:
    """Return one newline-delimited UTF-8 control message."""
    return json.dumps(message, separators=(",", ":")).encode("utf-8") + b"\n"


def read_control_lines(sock: socket.socket):
    """Yield complete newline-delimited JSON messages from a TCP socket."""
    buffer = b""
    while True:
        chunk = sock.recv(4096)
        if not chunk:
            return
        buffer += chunk
        while b"\n" in buffer:
            raw, buffer = buffer.split(b"\n", 1)
            if raw:
                yield json.loads(raw.decode("utf-8"))


@dataclass
class Packet:
    """Routed sensing packet without model credentials."""

    packet_id: str
    source_id: int
    current_id: int
    destination_id: int
    created_at: float
    route: list[int] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    energy_mj: float = 0.0
    hop: int = 0
    telemetry: dict[str, Any] = field(default_factory=dict)
    payload_b64: str | None = None
    payload_mime: str | None = None

    @classmethod
    def new(
        cls,
        source_id: int,
        destination_id: int,
        telemetry: dict[str, Any],
        payload: bytes | None = None,
        payload_mime: str | None = None,
    ) -> "Packet":
        return cls(
            packet_id=uuid.uuid4().hex,
            source_id=source_id,
            current_id=source_id,
            destination_id=destination_id,
            created_at=time.time(),
            route=[source_id],
            telemetry=telemetry,
            payload_b64=base64.b64encode(payload).decode("ascii") if payload else None,
            payload_mime=payload_mime if payload else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "packet_id": self.packet_id,
            "source_id": self.source_id,
            "current_id": self.current_id,
            "destination_id": self.destination_id,
            "created_at": self.created_at,
            "route": self.route,
            "decisions": self.decisions,
            "energy_mj": self.energy_mj,
            "hop": self.hop,
            "telemetry": self.telemetry,
            "payload_b64": self.payload_b64,
            "payload_mime": self.payload_mime,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Packet":
        return cls(**raw)

    def forwarded(self, node_id: int, action: int, next_hops: list[int], power_mw: int) -> "Packet":
        clone = Packet.from_dict(self.to_dict())
        clone.current_id = node_id
        clone.route = [*self.route, node_id] if not self.route or self.route[-1] != node_id else list(self.route)
        clone.hop = self.hop + 1
        clone.decisions = [
            *self.decisions,
            {"node_id": node_id, "action": action, "next_hops": next_hops, "power_mw": power_mw},
        ]
        # Estimate local transmission energy until feedback arrives.
        clone.energy_mj = self.energy_mj + power_mw * 0.005
        return clone


class FragmentedUDP:
    """Fragmented JSON-over-UDP transport."""

    def __init__(self, bind: tuple[str, int], chunk_size: int = 1100) -> None:
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind(bind)
        self.socket.settimeout(0.5)
        self.chunk_size = chunk_size
        self._fragments: dict[tuple[str, int, str], dict[int, bytes]] = defaultdict(dict)
        self._expected: dict[tuple[str, int, str], tuple[int, float]] = {}

    def send(self, message: dict[str, Any], target: tuple[str, int]) -> None:
        encoded = json.dumps(message, separators=(",", ":")).encode("utf-8")
        message_id = uuid.uuid4().hex
        total = max(1, (len(encoded) + self.chunk_size - 1) // self.chunk_size)
        for index in range(total):
            chunk = encoded[index * self.chunk_size : (index + 1) * self.chunk_size]
            envelope = {"id": message_id, "index": index, "total": total, "data": base64.b64encode(chunk).decode("ascii")}
            self.socket.sendto(json.dumps(envelope, separators=(",", ":")).encode("utf-8"), target)

    def receive(self) -> tuple[dict[str, Any], tuple[str, int]] | None:
        self._expire()
        try:
            raw, address = self.socket.recvfrom(1500)
        except socket.timeout:
            return None
        envelope = json.loads(raw.decode("utf-8"))
        key = (address[0], address[1], envelope["id"])
        self._fragments[key][int(envelope["index"])] = base64.b64decode(envelope["data"])
        self._expected[key] = (int(envelope["total"]), time.monotonic())
        total, _ = self._expected[key]
        if len(self._fragments[key]) != total:
            return None
        payload = b"".join(self._fragments[key][i] for i in range(total))
        del self._fragments[key]
        del self._expected[key]
        return json.loads(payload.decode("utf-8")), address

    def _expire(self) -> None:
        cutoff = time.monotonic() - 10.0
        for key, (_, updated_at) in list(self._expected.items()):
            if updated_at < cutoff:
                self._expected.pop(key, None)
                self._fragments.pop(key, None)

    def close(self) -> None:
        self.socket.close()
