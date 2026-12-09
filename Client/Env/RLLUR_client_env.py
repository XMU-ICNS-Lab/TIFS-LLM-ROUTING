"""RLLUR client process for one UAV node."""
from __future__ import annotations

import json
import mimetypes
import queue
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from Agents.RLLUR_agent import Decision, RLLURAgent, build_state, update_trust
from Config.agent_config import RLLURConfig
from Utils.Socket_utils import FragmentedUDP, Packet, encode_control, read_control_lines


class ControlChannel:
    def __init__(self, address: tuple[str, int], node_id: int) -> None:
        self.socket = socket.create_connection(address, timeout=10)
        self.socket.settimeout(None)
        self._lock = threading.Lock()
        self.messages: queue.Queue[dict[str, Any]] = queue.Queue()
        self.send({"type": "register", "node_id": node_id})
        threading.Thread(target=self._receive, daemon=True).start()

    def _receive(self) -> None:
        try:
            for message in read_control_lines(self.socket):
                self.messages.put(message)
        except (ConnectionError, OSError, json.JSONDecodeError) as error:
            self.messages.put({"type": "control_error", "detail": str(error)})

    def send(self, message: dict[str, Any]) -> None:
        with self._lock:
            self.socket.sendall(encode_control(message))

    def close(self) -> None:
        self.socket.close()


class RLLURClient:
    def __init__(self, node_id: int, topology: dict[str, Any], apply_tx_power: bool = False) -> None:
        self.node_id = node_id
        self.topology = topology
        self.config = RLLURConfig(max_neighbors=int(topology.get("max_neighbors", 2)))
        self.node = topology["nodes"].get(str(node_id))
        if self.node is None:
            raise ValueError(f"node {node_id} is absent from the topology")
        self.server = topology["server"]
        self.server_node_id = int(self.server.get("node_id", -1))
        self.neighbor_ids = tuple(int(item) for item in self.node.get("neighbors", []))
        self.agent = RLLURAgent(self.neighbor_ids, self.config)
        self.trust = {neighbor: 0.5 for neighbor in self.neighbor_ids}
        self.last_feedback: dict[str, float] = {
            "pdr": 1.0,
            "latency_s": 0.0,
            "environment_indicator": 2.0,
            "jamming_probability": 0.0,
            "jammer_rss": 0.0,
            "energy_mj": 0.0,
        }
        self.battery = float(self.node.get("battery", 1.0))
        udp_bind = tuple(self.node.get("udp_bind", self.node["udp"]))
        self.udp = FragmentedUDP((str(udp_bind[0]), int(udp_bind[1])))
        control_tcp = tuple(self.server.get("tcp_advertise", self.server["tcp"]))
        self.control = ControlChannel((str(control_tcp[0]), int(control_tcp[1])), node_id)
        self.pending: dict[str, tuple[tuple[float, ...], Decision, float]] = {}
        self.seen_packets: set[str] = set()
        self.apply_tx_power = apply_tx_power
        self.feedback_timeout_s = max(0.1, float(topology.get("feedback_timeout_s", 5.0)))
        self.running = True

    def run(self, packets: int, interval_s: float, image: Path | None) -> None:
        source_id = int(self.topology.get("source_id", 0))
        sent = 0
        next_send_at = time.monotonic()
        while self.running:
            self._drain_control_messages()
            self._expire_pending()
            incoming = self.udp.receive()
            if incoming is not None:
                message, _ = incoming
                if message.get("type") == "packet":
                    self._handle_packet(Packet.from_dict(message["packet"]))
            if self.node_id == source_id and (packets == 0 or sent < packets) and time.monotonic() >= next_send_at:
                self._create_source_packet(image)
                sent += 1
                next_send_at = time.monotonic() + interval_s
            if packets and self.node_id == source_id and sent >= packets and not self.pending:
                # Stop after all source packets receive feedback or time out.
                self.running = False
        self.close()

    def _create_source_packet(self, image: Path | None) -> None:
        payload = image.read_bytes() if image else None
        payload_mime = mimetypes.guess_type(image.name)[0] if image else None
        telemetry = dict(self.node.get("telemetry", {}))
        telemetry["neighbor_table"] = self.node.get("observations", {})
        packet = Packet.new(self.node_id, self.server_node_id, telemetry, payload, payload_mime)
        self.control.send({"type": "packet_sent", "packet_id": packet.packet_id, "source_id": self.node_id})
        self._forward(packet)

    def _handle_packet(self, packet: Packet) -> None:
        if packet.packet_id in self.seen_packets or self.node_id in packet.route:
            return
        self.seen_packets.add(packet.packet_id)
        if packet.hop >= int(self.topology.get("max_hops", 10)):
            return
        self._forward(packet)

    def _forward(self, packet: Packet) -> None:
        valid_neighbors = tuple(node for node in self.neighbor_ids if node not in packet.route)
        if not valid_neighbors:
            return
        state = self._state(packet.hop)
        decision = self.agent.select_action(state)
        selected = tuple(node for node in decision.next_hops if node in valid_neighbors)
        if not selected:
            selected = (valid_neighbors[0],)
        # Remove visited relays before transmission.
        decision = Decision(decision.action, selected, decision.power_mw)
        if self.apply_tx_power:
            self._set_tx_power(decision.power_mw)
        forwarded = packet.forwarded(self.node_id, decision.action, list(selected), decision.power_mw)
        self.pending[packet.packet_id] = (state, decision, time.monotonic())
        for next_hop in selected:
            target = self._address_for(next_hop)
            self.udp.send({"type": "packet", "packet": forwarded.to_dict()}, target)

    def _address_for(self, node_id: int) -> tuple[str, int]:
        if node_id == self.server_node_id:
            address = self.server.get("udp_advertise", self.server["udp"])
        else:
            node = self.topology["nodes"].get(str(node_id))
            if node is None:
                raise ValueError(f"no UDP address configured for next hop {node_id}")
            address = node.get("udp_advertise", node["udp"])
        return str(address[0]), int(address[1])

    def _state(self, hop: int) -> tuple[float, ...]:
        observations = {int(key): value for key, value in self.node.get("observations", {}).items()}
        return build_state(self.neighbor_ids, observations, self.trust, self.config, self.last_feedback, hop, self.battery)

    def _drain_control_messages(self) -> None:
        while True:
            try:
                message = self.control.messages.get_nowait()
            except queue.Empty:
                return
            if message.get("type") == "feedback":
                self._apply_feedback(message)
            elif message.get("type") == "control_error":
                raise ConnectionError(message["detail"])

    def _apply_feedback(self, feedback: dict[str, Any]) -> None:
        packet_id = str(feedback["packet_id"])
        pending = self.pending.pop(packet_id, None)
        self.last_feedback.update(
            {
                "pdr": float(feedback["pdr"]),
                "latency_s": float(feedback["latency_s"]),
                "environment_indicator": float(feedback["environment_indicator"]),
                "jamming_probability": float(feedback["jamming_probability"]),
                "jammer_rss": float(feedback.get("jammer_rss", 0.0)),
                "energy_mj": float(feedback["energy_mj"]),
            }
        )
        if pending is None:
            return
        state, decision, _ = pending
        delivered = 1.0 if feedback.get("delivery_success", False) else 0.0
        for neighbor in decision.next_hops:
            if neighbor in self.trust:
                self.trust[neighbor] = update_trust(
                    self.trust[neighbor], delivered, self.last_feedback["environment_indicator"], self.config
                )
        next_state = self._state(int(feedback.get("hop", 0)))
        selected_trust = sum(self.trust[node] for node in decision.next_hops if node in self.trust) / len(decision.next_hops)
        self.agent.remember_and_learn(state, decision, self.last_feedback, next_state, selected_trust)

    def _expire_pending(self) -> None:
        for packet_id, (state, decision, created_at) in list(self.pending.items()):
            if time.monotonic() - created_at <= self.feedback_timeout_s:
                continue
            self.pending.pop(packet_id)
            self.control.send({"type": "packet_timeout", "packet_id": packet_id})
            failed = {
                **self.last_feedback,
                "pdr": 0.0,
                "latency_s": self.config.latency_limit_s,
                "energy_mj": 0.0,
                "environment_indicator": self.last_feedback["environment_indicator"],
                "jamming_probability": self.last_feedback["jamming_probability"],
            }
            for neighbor in decision.next_hops:
                if neighbor in self.trust:
                    self.trust[neighbor] = update_trust(
                        self.trust[neighbor], 0.0, failed["environment_indicator"], self.config
                    )
            self.agent.remember_and_learn(state, decision, failed, self._state(0), 0.0)

    def _set_tx_power(self, power_mw: int) -> None:
        interface = str(self.node.get("wireless_interface", "wlan0"))
        try:
            subprocess.run(["iwconfig", interface, "txpower", str(power_mw)], check=True, capture_output=True, text=True)
        except (OSError, subprocess.CalledProcessError) as error:
            print(f"warning: could not set {interface} txpower to {power_mw} mW: {error}")

    def close(self) -> None:
        self.running = False
        self.control.close()
        self.udp.close()
