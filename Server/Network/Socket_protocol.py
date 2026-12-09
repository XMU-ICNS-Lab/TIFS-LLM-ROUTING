"""Transport helpers kept with the server so it can be deployed independently."""
from __future__ import annotations

import base64
import json
import socket
import time
import uuid
from collections import defaultdict
from typing import Any


def encode_control(message: dict[str, Any]) -> bytes:
    return json.dumps(message, separators=(",", ":")).encode("utf-8") + b"\n"


def read_control_lines(sock: socket.socket):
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


class FragmentedUDP:
    """Reassemble UDP fragments from clients."""

    def __init__(self, bind: tuple[str, int]) -> None:
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind(bind)
        self.socket.settimeout(0.5)
        self._fragments: dict[tuple[str, int, str], dict[int, bytes]] = defaultdict(dict)
        self._expected: dict[tuple[str, int, str], tuple[int, float]] = {}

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
        payload = b"".join(self._fragments[key][index] for index in range(total))
        self._fragments.pop(key, None)
        self._expected.pop(key, None)
        return json.loads(payload.decode("utf-8")), address

    def _expire(self) -> None:
        cutoff = time.monotonic() - 10.0
        for key, (_, updated_at) in list(self._expected.items()):
            if updated_at < cutoff:
                self._expected.pop(key, None)
                self._fragments.pop(key, None)

    def close(self) -> None:
        self.socket.close()
