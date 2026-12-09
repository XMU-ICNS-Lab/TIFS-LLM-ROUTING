"""RLLUR agent with utility, trust, and risk heads."""
from __future__ import annotations

import itertools
import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn

from Config.agent_config import RLLURConfig


class MLP(nn.Module):
    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(inputs, 128), nn.ReLU(), nn.Linear(128, outputs))
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=0.0, std=0.01)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.layers(state)


@dataclass(frozen=True)
class Decision:
    action: int
    next_hops: tuple[int, ...]
    power_mw: int


@dataclass(frozen=True)
class Experience:
    state: tuple[float, ...]
    action: int
    utility: float
    risk: float
    next_state: tuple[float, ...]
    trust_target: float
    environment_indicator: float
    jamming_probability: float


class RLLURAgent:
    """Local RLLUR agent for one UAV."""

    def __init__(self, neighbor_ids: Sequence[int], config: RLLURConfig = RLLURConfig()) -> None:
        if not neighbor_ids:
            raise ValueError("RLLUR requires at least one configured next-hop neighbor")
        if len(neighbor_ids) > config.max_neighbors:
            raise ValueError("Increase max_neighbors to cover this node's configured neighbors")
        self.neighbor_ids = tuple(neighbor_ids)
        self.config = config
        self.route_sets = tuple(
            combo
            for count in range(1, min(config.max_parallel_relays, len(self.neighbor_ids)) + 1)
            for combo in itertools.combinations(self.neighbor_ids, count)
        )
        self.action_table = tuple((route, power) for route in self.route_sets for power in config.power_levels_mw)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        outputs = len(self.action_table)
        self.q_net = MLP(config.state_size, outputs).to(self.device)
        self.t_net = MLP(config.state_size, outputs).to(self.device)
        self.r_net = MLP(config.state_size, outputs).to(self.device)
        self.q_optimizer = torch.optim.Adam(self.q_net.parameters(), lr=config.learning_rate)
        self.t_optimizer = torch.optim.Adam(self.t_net.parameters(), lr=config.learning_rate)
        self.r_optimizer = torch.optim.Adam(self.r_net.parameters(), lr=config.learning_rate)
        self.buffer: deque[Experience] = deque(maxlen=config.replay_capacity)

    def select_action(self, state: Sequence[float]) -> Decision:
        self._check_state(state)
        with torch.no_grad():
            tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            logits = self.q_net(tensor) + self.t_net(tensor) - self.r_net(tensor)
            probabilities = torch.softmax(logits, dim=1).squeeze(0)
            action = int(torch.multinomial(probabilities, 1).item())
        route, power = self.action_table[action]
        return Decision(action=action, next_hops=route, power_mw=power)

    def remember_and_learn(
        self,
        state: Sequence[float],
        decision: Decision,
        feedback: dict,
        next_state: Sequence[float],
        trust_target: float,
    ) -> None:
        self._check_state(state)
        self._check_state(next_state)
        utility = self.utility(feedback["pdr"], feedback["latency_s"], feedback["energy_mj"])
        risk = self.qos_risk(feedback["pdr"], feedback["latency_s"])
        self.buffer.append(
            Experience(
                tuple(float(x) for x in state), decision.action, utility, risk,
                tuple(float(x) for x in next_state), float(trust_target),
                float(feedback["environment_indicator"]), float(feedback["jamming_probability"]),
            )
        )
        if len(self.buffer) >= self.config.batch_size:
            self._learn_batch(random.sample(self.buffer, self.config.batch_size))

    def utility(self, pdr: float, latency_s: float, energy_mj: float) -> float:
        c = self.config
        return c.utility_pdr_weight * pdr - c.utility_latency_weight * latency_s - c.utility_energy_weight * energy_mj + c.utility_bias

    def qos_risk(self, pdr: float, latency_s: float) -> float:
        c = self.config
        latency_risk = c.latency_penalty if latency_s > c.latency_limit_s else 0.0
        pdr_risk = c.pdr_penalty if pdr < c.pdr_limit else 0.0
        return latency_risk + pdr_risk

    def _learn_batch(self, batch: list[Experience]) -> None:
        states = torch.tensor([item.state for item in batch], dtype=torch.float32, device=self.device)
        actions = torch.tensor([item.action for item in batch], dtype=torch.int64, device=self.device).unsqueeze(1)
        utilities = torch.tensor([item.utility for item in batch], dtype=torch.float32, device=self.device).unsqueeze(1)
        risks = torch.tensor([item.risk for item in batch], dtype=torch.float32, device=self.device).unsqueeze(1)
        trusts = torch.tensor([item.trust_target for item in batch], dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.tensor([item.next_state for item in batch], dtype=torch.float32, device=self.device)

        current_q = self.q_net(states).gather(1, actions)
        with torch.no_grad():
            target_q = utilities + self.config.discount_factor * self.q_net(next_states).max(dim=1, keepdim=True).values
        q_loss = nn.functional.mse_loss(current_q, target_q)
        self.q_optimizer.zero_grad()
        q_loss.backward()
        self.q_optimizer.step()

        trust_loss = nn.functional.mse_loss(self.t_net(states).gather(1, actions), trusts)
        self.t_optimizer.zero_grad()
        trust_loss.backward()
        self.t_optimizer.step()

        risk_loss = nn.functional.mse_loss(self.r_net(states).gather(1, actions), risks)
        self.r_optimizer.zero_grad()
        risk_loss.backward()
        self.r_optimizer.step()

    def _check_state(self, state: Sequence[float]) -> None:
        if len(state) != self.config.state_size:
            raise ValueError(f"RLLUR state must have {self.config.state_size} features, got {len(state)}")


def update_trust(old_value: float, pdr: float, environment_indicator: float, config: RLLURConfig) -> float:
    """Update neighbor trust from forwarding feedback."""
    environment = min(3.0, max(1.0, environment_indicator))
    if pdr >= config.trust_success_threshold:
        new_value = config.trust_alpha * old_value + (1.0 - config.trust_alpha) * config.trust_up * environment
    else:
        new_value = config.trust_alpha * old_value - (1.0 - config.trust_alpha) * config.trust_down * environment
    return min(config.trust_max, max(config.trust_min, new_value))


def build_state(
    neighbor_ids: Sequence[int],
    neighbor_observations: dict[int, dict],
    trust: dict[int, float],
    config: RLLURConfig,
    feedback: dict,
    hop: int,
    battery: float,
) -> tuple[float, ...]:
    """Build a padded 4N+8 routing state."""
    features: list[float] = [float(len(neighbor_ids))]
    for neighbor_id in list(neighbor_ids)[: config.max_neighbors]:
        observation = neighbor_observations.get(neighbor_id, {})
        features.extend(
            [
                float(observation.get("relative_distance", 0.0)),
                float(observation.get("speed", 0.0)),
                float(observation.get("channel_gain", 0.0)),
                float(trust.get(neighbor_id, 0.5)),
            ]
        )
    features.extend([0.0] * (4 * (config.max_neighbors - min(len(neighbor_ids), config.max_neighbors))))
    features.extend(
        [
            float(feedback.get("jammer_rss", 0.0)),
            float(battery),
            float(feedback.get("environment_indicator", 2.0)),
            float(feedback.get("jamming_probability", 0.0)),
            float(hop),
            float(feedback.get("pdr", 1.0)),
            float(feedback.get("latency_s", 0.0)),
        ]
    )
    if len(features) != config.state_size:
        raise AssertionError("state construction no longer matches the 4N+8 RLLUR definition")
    return tuple(features)
