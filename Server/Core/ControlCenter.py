"""Single control-center server for the RLLUR hardware experiment."""
from __future__ import annotations

import json
import socket
import threading
import time
from collections import deque
from typing import Any

from LLM.LLM_interface import get_llm_provider
from Network.Socket_protocol import FragmentedUDP, encode_control, read_control_lines


class ClientRegistry:
    def __init__(self) -> None:
        self._clients: dict[int, socket.socket] = {}
        self._locks: dict[int, threading.Lock] = {}
        self._registry_lock = threading.Lock()

    def register(self, node_id: int, client: socket.socket) -> None:
        with self._registry_lock:
            previous = self._clients.get(node_id)
            self._clients[node_id] = client
            self._locks[node_id] = threading.Lock()
        if previous and previous is not client:
            previous.close()
        print(f"registered client node {node_id}")

    def send(self, node_id: int, message: dict[str, Any]) -> None:
        with self._registry_lock:
            client = self._clients.get(node_id)
            lock = self._locks.get(node_id)
        if client is None or lock is None:
            return
        try:
            with lock:
                client.sendall(encode_control(message))
        except OSError:
            with self._registry_lock:
                self._clients.pop(node_id, None)
                self._locks.pop(node_id, None)


class SlidingPDR:
    def __init__(self, window_size: int) -> None:
        self.outcomes: deque[bool] = deque(maxlen=window_size)
        self.reported: set[str] = set()
        self.finished: set[str] = set()
        self._lock = threading.Lock()

    def reported_packet(self, packet_id: str) -> None:
        with self._lock:
            self.reported.add(packet_id)

    def complete(self, packet_id: str, delivered: bool) -> float:
        with self._lock:
            if packet_id in self.finished:
                return self.pdr
            self.finished.add(packet_id)
            self.outcomes.append(delivered)
            return self.pdr

    @property
    def pdr(self) -> float:
        return sum(self.outcomes) / len(self.outcomes) if self.outcomes else 1.0


class ControlCenter:
    def __init__(self, topology: dict[str, Any]) -> None:
        self.topology = topology
        server = topology["server"]
        self.server_node_id = int(server.get("node_id", -1))
        udp_bind = server.get("udp_bind", server["udp"])
        tcp_bind = server.get("tcp_bind", server["tcp"])
        self.udp = FragmentedUDP((str(udp_bind[0]), int(udp_bind[1])))
        self.tcp_address = str(tcp_bind[0]), int(tcp_bind[1])
        self.registry = ClientRegistry()
        self.metrics = SlidingPDR(int(topology.get("pdr_window", 10)))
        self.llm = get_llm_provider()
        self.delivered_packets: set[str] = set()
        self.running = True

    def start(self) -> None:
        threading.Thread(target=self._serve_tcp, daemon=True).start()
        print(f"RLLUR control center: UDP {self.udp.socket.getsockname()}, TCP {self.tcp_address}")
        while self.running:
            incoming = self.udp.receive()
            if incoming is None:
                continue
            message, _ = incoming
            if message.get("type") == "packet":
                self._receive_packet(message["packet"])

    def _serve_tcp(self) -> None:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(self.tcp_address)
        listener.listen()
        while self.running:
            try:
                client, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=self._handle_control_client, args=(client,), daemon=True).start()

    def _handle_control_client(self, client: socket.socket) -> None:
        try:
            for message in read_control_lines(client):
                message_type = message.get("type")
                if message_type == "register":
                    self.registry.register(int(message["node_id"]), client)
                elif message_type == "packet_sent":
                    self.metrics.reported_packet(str(message["packet_id"]))
                elif message_type == "packet_timeout":
                    self.metrics.complete(str(message["packet_id"]), False)
        except (ConnectionError, OSError, json.JSONDecodeError):
            client.close()

    def _receive_packet(self, packet: dict[str, Any]) -> None:
        packet_id = str(packet["packet_id"])
        if packet_id in self.delivered_packets:
            return
        self.delivered_packets.add(packet_id)
        latency_s = max(0.0, time.time() - float(packet["created_at"]))
        pdr = self.metrics.complete(packet_id, True)
        inference_request = {
            "task": "infer_routing_context",
            "telemetry": packet.get("telemetry", {}),
            "payload_b64": packet.get("payload_b64"),
            "payload_mime": packet.get("payload_mime"),
            "route": packet.get("route", []),
            "latency_s": latency_s,
        }
        recipients = set(int(node) for node in packet.get("route", []))
        recipients.update(int(item["node_id"]) for item in packet.get("decisions", []))
        threading.Thread(
            target=self._infer_and_send_feedback,
            args=(packet, packet_id, pdr, latency_s, inference_request, recipients),
            daemon=True,
        ).start()

    def _infer_and_send_feedback(
        self,
        packet: dict[str, Any],
        packet_id: str,
        pdr: float,
        latency_s: float,
        inference_request: dict[str, Any],
        recipients: set[int],
    ) -> None:
        llm_result = self.llm.infer(inference_request)
        feedback = {
            "type": "feedback",
            "packet_id": packet_id,
            "delivery_success": True,
            "pdr": pdr,
            "latency_s": latency_s,
            "energy_mj": float(packet.get("energy_mj", 0.0)),
            "environment_indicator": llm_result["environment_indicator"],
            "jamming_probability": llm_result["jamming_probability"],
            "jammer_rss": float(packet.get("telemetry", {}).get("jammer_rss", 0.0)),
            "hop": int(packet.get("hop", 0)),
        }
        for node_id in recipients:
            self.registry.send(node_id, feedback)
        print(f"packet={packet_id[:8]} route={packet.get('route')} pdr={pdr:.3f} latency={latency_s:.3f}s")

    def close(self) -> None:
        self.running = False
        self.udp.close()
