# RLLUR UAV Routing Experiment

Distributed experiment code for reinforcement-learning-based UAV routing. Each UAV runs a local RLLUR agent; the control center measures delivery and returns routing-context feedback.

## Project layout

```text
Client/                         # Deploy on every UAV node
├── Agents/RLLUR_agent.py       # Utility, trust, and risk networks
├── Config/                     # Agent and topology configuration
├── Env/RLLUR_client_env.py     # Forwarding loop and online learning
├── Utils/Socket_utils.py       # TCP control and fragmented-UDP transport
├── main_RLLUR.py               # UAV entry point
└── topology.example.json       # Copy to topology.json before deployment
Server/                         # Deploy at the control center
├── Config/global_config.py     # Topology loader
├── Core/ControlCenter.py       # PDR accounting and feedback dispatch
├── LLM/LLM_interface.py        # vLLM/Qwen adapter with local fallback
├── Network/Socket_protocol.py  # Server-side transport helpers
└── main_Server.py              # Control-center entry point
```

## Network and topology

Copy `Client/topology.example.json` to `Client/topology.json`. Use the same topology on the server and every UAV, then assign each client its own `--node-id`.

`*_bind` fields are local listening addresses. `udp` and `tcp` are the reachable addresses advertised to other machines. Do not place `0.0.0.0` in an advertised address: it is valid for binding only. The included example runs every process on one host; for a multi-UAV deployment, replace every advertised `udp` address and the server `tcp` address with that host's LAN address.

### Dual-radio deployment

The hardware deployment uses two independent radios. `wlan0` is the UAV data plane: configure it as an unmanaged IBSS/Ad-Hoc interface with the same ESSID (`RoutingAdHocNet`), channel 6 (2437 MHz), and static addresses `192.168.70.70/24` through `192.168.70.77/24` for node IDs 0 through 7. A classic IBSS is peer-to-peer and has no automatic mesh routing; `neighbors` must therefore contain only physically reachable UAVs, while this project performs relay selection in the application layer.

`wlan1` connects to an ordinary Wi-Fi network or hotspot for remote access and the control-center link. The control center does not join the Ad-Hoc network: advertise its `server.udp` and `server.tcp` addresses on the management/control network instead. Keep `wlan0` unmanaged by NetworkManager so it does not overwrite the IBSS configuration; use a boot-time service or script to create the IBSS after the radio is ready. On older RTL8192CU USB adapters, disable Wi-Fi power saving and scan MAC randomization if the management link disconnects or cannot rediscover its SSID.

The data plane is fragmented JSON over UDP: source → selected relay(s) → control-center `server.node_id`. Each client also maintains one TCP connection to the control center. After the server receives a unique packet, it calculates PDR/latency, performs optional LLM context inference, and sends feedback over TCP to every node recorded in the route. The server node ID is a logical destination and must not duplicate a UAV node ID. Use ports that do not conflict on the same device, set `feedback_timeout_s` higher than the LLM timeout, and keep optional image payloads small because UDP has no retransmission in this example.

Before starting the experiment, verify that `wlan0` reports `Mode:Ad-Hoc` and its assigned `192.168.70.7x/24` address, and that `wlan1` is connected (`nmcli device status`).

## Run

Use Python 3.9+ and install the client dependency:

```powershell
pip install -r Client/requirements.txt
python Server/main_Server.py --topology Client/topology.json
```

Start one client process for each configured UAV:

```powershell
python Client/main_RLLUR.py --node-id 0 --topology Client/topology.json --packets 100 --image Client/test.jpg
python Client/main_RLLUR.py --node-id 1 --topology Client/topology.json
```

Use `--apply-tx-power` only on a UAV whose wireless interface is configured for `iwconfig`; omit it for desktop tests.

## Optional local Qwen/vLLM inference

Without configuration, the server uses a deterministic local heuristic. To use vLLM endpoint (for example, Qwen), start the model service with a model name that matches `RLLUR_LLM_MODEL`, then set runtime-only environment variables on the control-center host:

```powershell
$env:RLLUR_LLM_BASE_URL = "http://127.0.0.1:8001/v1"
$env:RLLUR_LLM_MODEL = "qwen3.5-27B"
$env:RLLUR_LLM_API_KEY = "set-this-at-runtime"
$env:RLLUR_LLM_TIMEOUT_S = "3"
$env:RLLUR_LLM_ENABLE_THINKING = "false"
```

The adapter calls `/v1/chat/completions`; a valid response is `{"environment_indicator": 2, "jamming_probability": 0.62}`. The indicator must be `1`, `2`, or `3`, and the probability must be in `[0, 1]`. Set `RLLUR_LLM_SEND_IMAGE=false` to send telemetry only, or use `--image` to include an image with its detected MIME type. Model credentials stay on the control-center host and are never embedded in packets or source code. `RLLUR_LLM_ENDPOINT` can be used instead when a complete chat-completions URL is required.
