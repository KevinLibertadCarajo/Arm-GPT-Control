# Arm-GPT-Control

Local control stack that lets **GPT-6.2 Astra** look at a tabletop and move a **Seeed reBot B601-DM** arm in small, bounded steps.

ChatGPT in a browser cannot command the arm. A laptop process holds the motors, cameras, and workspace limits. A second process calls the OpenAI Responses API with stills from two cameras and a handful of tools.

This repository documents that setup and keeps a copy of the GPT-layer scripts. The arm still needs the Seeed / LeRobot checkout for the URDF and motor driver.

## What talks to what

```mermaid
flowchart LR
  phone["iPhone DroidCam\nscene camera"] --> loopback["/dev/video6"]
  wrist["RealSense D405\nwrist color"] --> video11["/dev/video11"]
  loopback --> bridge["b601_astra.py serve\nlocalhost:8765"]
  video11 --> bridge
  can["USB-CAN HDSC\n/dev/ttyACM0"] --> bridge
  bridge --> arm["B601-DM 6-DOF + gripper"]
  openai["b601_openai.py\ngpt-6.2-astra"] -->|"look / nudge / gripper / grasp"| bridge
  openai -->|"Responses API"| api["platform.openai.com"]
```

| Piece | Role |
| --- | --- |
| `tools/b601_astra.py serve` | ENABLE the motors, serve HTTP on `127.0.0.1:8765`, clip every move |
| `tools/b601_openai.py` | Send phone + wrist JPEGs to GPT-6.2 Astra and execute tool calls |
| `tools/b601_pick_place.py` | Kinematics, joint limits, 2° packet steps, pose checks |
| DroidCam | Scene camera from the iPhone over Wi-Fi |
| D405 | Wrist camera along the gripper |
| OpenAI API key | `platform.openai.com` secret, **not** a ChatGPT Plus login |

## Hardware

- Seeed **reBot B601-DM** (Damiao motors, 6-DOF + parallel gripper)
- USB-CAN adapter: `usb-HDSC_CDC_Device_00000000050C-if00` → `/dev/ttyACM0`
- iPhone **DroidCam** on the same Wi-Fi LAN (last used `172.22.102.167:4747`)
- Intel **RealSense D405** wrist color node (on this laptop, `/dev/video11`; IR is nearby)

Robot-base axes, in meters:

- **+X** forward (away from the base, along the table)
- **+Y** left
- **+Z** up

Wrist orientation is **held** during nudges. The model cannot fold into a new top-down grasp.

### Joints, counted from the table

1. `shoulder_pan` — base yaw
2. `shoulder_lift` — pitches the upper-arm tube
3. `elbow_flex` — hinge at the **start of the forearm** (the one that must stay bent)
4. `wrist_flex` / `wrist_yaw` / `wrist_roll` — wrist stack

`elbow_flex` upper limit is **0°** (nearly straight). A usable start is about **−15° to −40°**. Pushing **+X** straightens that elbow.

## Safety

- Type **ENABLE** only with the workspace clear and a hand ready to support the arm.
- Stopping `serve` (Ctrl+C, kill, crash) is supposed to drop torque. A SIGTERM can skip disconnect and **leave torque on**. If the arm will not move by hand, the motors are still holding.
- Warn and support the arm **before** dropping torque. The arm will sag.
- Do not run the driver `safe_zero` on the table. That drives every joint toward 0° and straightens the elbow.
- Do not redefine factory zero just to pass a pose check.
- Workspace box used on this table: **X 0.12–0.40 m, Y −0.20–0.25 m, Z 0.05–0.35 m**. Bounds apply to the model `end_link`, not the fingertips. There is no full collision checker.
- Inverse kinematics keeps **2°** of keep-out inside each arm joint limit so feedback cannot graze the 0° elbow stop.
- Each motor packet is still capped at **2°** on the arm and **8°** on the gripper.

## Cameras

DroidCam must be running **before** `serve` opens `/dev/video6`:

```bash
droidcam-cli -nocontrols -dev=/dev/video6 -size=640x480 PHONE_IP 4747
```

Replace `PHONE_IP` with the address shown in the iPhone DroidCam app. Keep the app open on Wi-Fi.

`serve` then uses:

- `--camera 6` phone / scene
- `--wrist 11` D405 color

GPT only sees **stills** when `look()` runs (plus one pair at the start of `b601_openai.py`). Resolution is 640×480.

## GPT tools

| Tool | What it does |
| --- | --- |
| `look()` | Phone JPEG + wrist JPEG + current XYZ / joints / gripper opening |
| `nudge(dx_mm, dy_mm, dz_mm)` | Translate the tool. Caps: **30 mm X**, **20 mm Y**, **20 mm Z** per call |
| `gripper(opening_mm)` | Set tip-to-tip opening. **0** closed, **100** fully open (~100 mm). Linear motor map, not caliper-calibrated |
| `grasp()` | Close from the **current** opening with limited FORCE_POS until the fingers stall. Does not open. Does not nudge |
| `finish(summary)` | Stop the loop |

Pick sequence the model is instructed to use:

1. `gripper(opening_mm=100)` — open 10 cm
2. `nudge` + `look` until the object sits between the pads
3. `grasp()` — squeeze until contact
4. If `contact` is true, lift with **+Z**. If `empty`, do not lift

`grasp()` is a **stall heuristic**, not a force sensor. An empty pinch (fingers meet near 0 mm) is reported as `empty`.

## Run it

Use the existing venv and the Seeed project tree (URDF lives there):

```bash
source ~/.local/share/vla-chess-robot/venv/bin/activate
cd "/path/to/vla-chess-robot-main"
```

1. Connect DroidCam (command above).
2. Support the arm, then:

```bash
printf 'ENABLE\n' | python tools/b601_astra.py serve \
  --camera 6 --wrist 11 \
  --port /dev/serial/by-id/usb-HDSC_CDC_Device_00000000050C-if00 \
  --bounds 0.12 0.40 -0.20 0.25 0.05 0.35
```

3. In another shell, with the same venv:

```bash
python tools/b601_openai.py 'grasp the object and lift it 1 cm'
```

The OpenAI key is read from `~/Documents/CHESS API KEY OPENAI.txt` (first line, `sk-…`) or from `OPENAI_API_KEY`. Never commit that file. A ChatGPT website subscription is not an API key.

Check pose without enabling torque:

```bash
python tools/b601_pick_place.py pose \
  --port /dev/serial/by-id/usb-HDSC_CDC_Device_00000000050C-if00
```

Bridge endpoints while `serve` is up:

- `GET /health` `/status` `/snapshot/phone` `/snapshot/wrist`
- `POST /nudge` `{dx,dy,dz}` in meters
- `POST /gripper` `{opening_mm}`
- `POST /grasp`

## Dependencies

Python 3.11 venv at `~/.local/share/vla-chess-robot/venv`:

- `lerobot==0.4.4`
- `lerobot-robot-seeed-b601==1.0.5`
- `motorbridge==0.5.6`
- `openai` (Responses API)
- `numpy`, `scipy`, `opencv-python-headless`

`droidcam-cli` is installed at `~/.local/bin/droidcam-cli` onto a `v4l2loopback` device.

## What this is not

- Not keyboard teach (`b601_pick_place.py record`) and not VR teleop
- Not a trained VLA policy
- Not calibrated millimetre metrology
- Not able to return to a manufacturer “all joints zero” pose on a tabletop
