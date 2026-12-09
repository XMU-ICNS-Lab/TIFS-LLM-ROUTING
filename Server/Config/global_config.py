"""Load the control-center topology configuration."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_topology(path: Path) -> dict[str, Any]:
    """Load and validate the server topology."""
    with path.open("r", encoding="utf-8") as stream:
        topology = json.load(stream)
    if "server" not in topology or "nodes" not in topology:
        raise ValueError("拓扑配置必须包含 server 和 nodes 字段")
    return topology
