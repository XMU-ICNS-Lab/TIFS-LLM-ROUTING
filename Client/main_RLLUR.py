"""RLLUR entry point for one UAV node."""
from __future__ import annotations

import argparse
from pathlib import Path

from Config.global_config import load_topology
from Env.RLLUR_client_env import RLLURClient


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 UAV 侧 RLLUR 客户端")
    parser.add_argument("--node-id", type=int, required=True, help="当前 UAV 节点编号")
    parser.add_argument("--topology", type=Path, default=Path("topology.json"), help="网络拓扑配置文件")
    parser.add_argument("--packets", type=int, default=0, help="源节点发送包数量；0 表示持续发送")
    parser.add_argument("--interval", type=float, default=1.0, help="源节点发包间隔（秒）")
    parser.add_argument("--image", type=Path, help="可选图像载荷，发送给控制中心的大模型接口")
    parser.add_argument("--apply-tx-power", action="store_true", help="将 RLLUR 选择的功率写入无线网卡")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = RLLURClient(args.node_id, load_topology(args.topology), args.apply_tx_power)
    try:
        client.run(args.packets, args.interval, args.image)
    except KeyboardInterrupt:
        client.close()


if __name__ == "__main__":
    main()
