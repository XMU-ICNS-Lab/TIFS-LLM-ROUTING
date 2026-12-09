"""RLLUR control-center entry point."""
from __future__ import annotations

import argparse
from pathlib import Path

from Config.global_config import load_topology
from Core.ControlCenter import ControlCenter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 RLLUR 控制中心服务端")
    parser.add_argument("--topology", type=Path, default=Path("topology.json"), help="网络拓扑配置文件")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    center = ControlCenter(load_topology(args.topology))
    try:
        center.start()
    except KeyboardInterrupt:
        center.close()


if __name__ == "__main__":
    main()
