"""Local bridge: DroidCam frames + bounded B601 moves for Cursor GPT 6.2 Astra.

ChatGPT in a browser cannot command the arm. Select GPT 6.2 Astra in Cursor,
start this server after ENABLE, then ask Astra to look and move.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b601_pick_place as b601

DEFAULT_ARM = "/dev/serial/by-id/usb-HDSC_CDC_Device_00000000050C-if00"
DEFAULT_BOUNDS = (0.12, 0.40, -0.20, 0.25, 0.05, 0.35)
DEFAULT_WRIST_CAMERA = 11
# Per ChatGPT command. Internal packets still walk 2° at a time.
MAX_NUDGE_M = np.array([0.030, 0.020, 0.020])
IK_MARGIN_DEG = 2.0
# Linear model: motor 0 deg = closed, README open -180 deg = 100 mm tip-to-tip
# (2 × 50 mm URDF finger travel). Not a metrology calibration.
GRIPPER_CLOSED_DEG = 0.0
GRIPPER_OPEN_DEG = -180.0
GRIPPER_OPEN_M = 0.10
GRASP_OPEN_M = 0.10
GRASP_EMPTY_M = 0.0015
GRASP_FORCE_RATIO = 0.03
GRASP_STALL_DEG = 0.4
GRASP_STALL_COUNT = 5
GRASP_MIN_CLOSE_DEG = 2.0
GRASP_CLOSE_SPEED_DEG_S = 12.0
HTTP_HOST = "127.0.0.1"
HTTP_PORT = 8765
LATEST_JPEG = Path("/tmp/b601-astra-view.jpg")
DROIDCAM_CLI = Path.home() / ".local/bin/droidcam-cli"


def list_cameras():
    rows = []
    for index in range(16):
        name = Path(f"/sys/class/video4linux/video{index}/name")
        if name.exists():
            rows.append((index, name.read_text().strip()))
    return rows


def droidcam_index():
    for index, name in list_cameras():
        if "droidcam" in name.lower():
            return index
    raise RuntimeError("No DroidCam Virtual Camera node. Is v4l2loopback loaded?")


def encode_jpeg(rgb):
    import cv2

    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("JPEG encode failed.")
    return encoded.tobytes()


def label_frame(rgb, text):
    import cv2

    frame = np.ascontiguousarray(rgb.copy())
    cv2.putText(frame, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
    return frame


def save_snapshot(camera_index, output):
    import cv2

    camera = b601.open_camera(camera_index)
    try:
        deadline = time.monotonic() + 1.0
        image, _ = b601.read_camera(camera)
        while time.monotonic() < deadline:
            image, _ = b601.read_camera(camera)
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            raise RuntimeError(f"Could not save {output}")
        return image, output
    finally:
        camera.release()


def parse_bounds(values):
    bounds = np.asarray(values, dtype=float).reshape(3, 2)
    if not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Use finite, increasing min/max bounds for each axis.")
    return bounds


def connect_robot(port, bounds):
    from lerobot_robot_seeed_b601.config_seeed_b601_dm_follower import SeeedB601DMFollowerConfig
    from lerobot_robot_seeed_b601.seeed_b601_dm_follower import SeeedB601DMFollower

    class TeachFollower(SeeedB601DMFollower):
        def _add_motors_to_bus(self):
            super()._add_motors_to_bus()
            for name in b601.JOINTS:
                self.motors[name] = b601.LimitedArmMotor(self.motors[name])
            self.motors["gripper"] = b601.ClosingSpeedGripperMotor(self.motors["gripper"])

        def safe_zero(self, *args, **kwargs):
            return None

    model = b601.Kinematics(b601.URDF)
    config = SeeedB601DMFollowerConfig(
        id="b601-dm-astra", port=port, can_adapter="damiao",
        max_relative_target=dict.fromkeys(b601.JOINTS, b601.MAX_JOINT_STEP) | {"gripper": b601.GRIPPER_STEP},
        pos_vel_velocity=b601.DEFAULT_GRIPPER_SPEED_DEG_S, disable_torque_on_disconnect=True,
    )
    limits = b601.motor_limits(model, config)
    b601.check_pose(b601.probe_joint_degrees(port), model, limits, bounds)
    robot = TeachFollower(config)
    robot.connect(calibrate=False)
    b601.check_pose(b601.read_state(robot), model, limits, bounds)
    return robot, model, limits


def gripper_deg_to_m(deg):
    span = GRIPPER_CLOSED_DEG - GRIPPER_OPEN_DEG
    return GRIPPER_OPEN_M * (GRIPPER_CLOSED_DEG - float(deg)) / span


def gripper_m_to_deg(opening_m):
    opening_m = float(np.clip(opening_m, 0.0, GRIPPER_OPEN_M))
    span = GRIPPER_CLOSED_DEG - GRIPPER_OPEN_DEG
    return GRIPPER_CLOSED_DEG - (opening_m / GRIPPER_OPEN_M) * span


def clip_nudge(delta):
    return np.clip(np.asarray(delta, dtype=float), -MAX_NUDGE_M, MAX_NUDGE_M)


def max_nudge_mm():
    return {axis: int(round(float(limit) * 1000)) for axis, limit in zip("xyz", MAX_NUDGE_M)}


def working_arm_limits(limits):
    """Keep IK 2° inside hardware limits so feedback cannot graze 0° elbow."""
    out = np.array(limits[:6], dtype=float, copy=True)
    out[:, 0] = out[:, 0] + IK_MARGIN_DEG
    out[:, 1] = out[:, 1] - IK_MARGIN_DEG
    if np.any(out[:, 0] >= out[:, 1]):
        return np.array(limits[:6], dtype=float, copy=True)
    return out


def apply_nudge(robot, model, limits, bounds, dx, dy, dz):
    requested = np.array([dx, dy, dz], dtype=float)
    if not np.isfinite(requested).all():
        raise ValueError("Nudge must be finite meters.")
    requested = clip_nudge(requested)
    state = b601.read_state(robot)
    xyz = b601.check_pose(state, model, limits, bounds)
    destination = xyz + requested
    last_reason = "No inverse-kinematics solution."
    for _ in range(20):
        remaining = destination - xyz
        if np.linalg.norm(remaining) < 0.0003:
            return xyz.tolist()
        solution = None
        for scale in (1.0, 0.5, 0.25, 0.125, 0.05):
            trial = clip_nudge(remaining * scale)
            target = xyz + trial
            if np.any(target < bounds[:, 0]) or np.any(target > bounds[:, 1]):
                last_reason = f"Target {np.round(target, 4)} is outside workspace bounds."
                continue
            orientation = model.pose(state[:6])[:3, :3]
            solution = model.move(state[:6], target - xyz, orientation, working_arm_limits(limits))
            if solution is not None:
                break
            last_reason = (
                "No inverse-kinematics solution that stays 2 deg inside joint limits "
                "with the current wrist orientation. For +X, start with a more bent elbow."
            )
        if solution is None:
            raise RuntimeError(last_reason)
        goal = state.copy()
        goal[:6] = solution
        b601.send_joint_target(robot, goal)
        time.sleep(0.2)
        state = b601.read_state(robot)
        xyz = b601.check_pose(state, model, limits, bounds)
    return xyz.tolist()


def apply_gripper(robot, model, limits, bounds, opening_m):
    if not np.isfinite(opening_m):
        raise ValueError("Gripper opening must be a finite number of meters.")
    low, high = robot.config.joint_limits["gripper"]
    target = float(np.clip(gripper_m_to_deg(opening_m), low, high))
    state = b601.read_state(robot)
    xyz = b601.check_pose(state, model, limits, bounds)
    for _ in range(40):
        error = target - state[6]
        if abs(error) <= 0.5:
            break
        goal = state.copy()
        goal[6] = float(np.clip(state[6] + np.clip(error, -b601.GRIPPER_STEP, b601.GRIPPER_STEP), low, high))
        b601.send_joint_target(robot, goal)
        time.sleep(0.2)
        state = b601.read_state(robot)
        xyz = b601.check_pose(state, model, limits, bounds)
    opening = gripper_deg_to_m(state[6])
    return {
        "xyz": xyz.tolist(),
        "gripper_deg": float(state[6]),
        "opening_m": round(opening, 4),
        "opening_mm": round(opening * 1000, 1),
    }


def hold_gripper(robot, model, limits, bounds):
    state = b601.read_state(robot)
    xyz = b601.check_pose(state, model, limits, bounds)
    b601.send_joint_target(robot, state.copy())
    opening = gripper_deg_to_m(state[6])
    return state, xyz, opening


def apply_grasp(robot, model, limits, bounds):
    """Close from the current opening with limited FORCE_POS until stall."""
    low, high = robot.config.joint_limits["gripper"]
    closed_deg = float(np.clip(GRIPPER_CLOSED_DEG, low, high))
    motor = robot.motors["gripper"]
    closed_rad = math.radians(closed_deg)
    vel = math.radians(GRASP_CLOSE_SPEED_DEG_S)
    start = float(b601.read_state(robot)[6])
    prev = None
    stable = 0
    moved = False
    contact = False
    for _ in range(80):
        motor.send_force_pos(closed_rad, vel, GRASP_FORCE_RATIO)
        time.sleep(0.05)
        state = b601.read_state(robot)
        cur = float(state[6])
        if abs(cur - start) >= GRASP_MIN_CLOSE_DEG:
            moved = True
        if prev is not None and abs(cur - prev) < GRASP_STALL_DEG:
            stable += 1
        else:
            stable = 0
        prev = cur
        if moved and stable >= GRASP_STALL_COUNT:
            contact = True
            break
        if cur >= closed_deg - 1.0:
            break
    state, xyz, opening = hold_gripper(robot, model, limits, bounds)
    if opening <= GRASP_EMPTY_M:
        contact = False
    return {
        "xyz": xyz.tolist(),
        "gripper_deg": float(state[6]),
        "opening_m": round(opening, 4),
        "opening_mm": round(opening * 1000, 1),
        "contact": bool(contact),
        "empty": opening <= GRASP_EMPTY_M,
    }


class Bridge:
    def __init__(self, cameras, robot, model, limits, bounds):
        self.cameras = {name: b601.open_camera(index) for name, index in cameras.items()}
        self.camera_ids = dict(cameras)
        self.robot = robot
        self.model = model
        self.limits = limits
        self.bounds = bounds
        self.lock = threading.Lock()

    def grab(self):
        frames = {}
        with self.lock:
            for name, camera in self.cameras.items():
                frames[name], _ = b601.read_camera(camera)
        return frames

    def snapshot_bytes(self, which="both"):
        frames = self.grab()
        if which == "both":
            parts = [label_frame(frames[name], name) for name in frames]
            image = np.hstack(parts)
        elif which in frames:
            image = frames[which]
        else:
            raise ValueError(f"Unknown camera {which}. Use {', '.join(frames)} or both.")
        data = encode_jpeg(image)
        LATEST_JPEG.write_bytes(data)
        return data

    def status(self):
        with self.lock:
            state = b601.read_state(self.robot)
            xyz = b601.check_pose(state, self.model, self.limits, self.bounds)
        opening = gripper_deg_to_m(state[6])
        return {
            "xyz_m": [round(float(v), 4) for v in xyz],
            "joints_deg": [round(float(v), 3) for v in state],
            "gripper_opening_mm": round(opening * 1000, 1),
            "gripper_opening_m": round(opening, 4),
            "cameras": self.camera_ids,
            "max_nudge_mm": max_nudge_mm(),
            "gripper_open_mm": GRIPPER_OPEN_M * 1000,
            "bounds_m": self.bounds.reshape(-1).tolist(),
        }

    def nudge(self, payload):
        dx = float(payload.get("dx", 0))
        dy = float(payload.get("dy", 0))
        dz = float(payload.get("dz", 0))
        with self.lock:
            xyz = apply_nudge(self.robot, self.model, self.limits, self.bounds, dx, dy, dz)
        return {"xyz_m": [round(v, 4) for v in xyz]}

    def gripper(self, payload):
        if "opening_mm" in payload:
            opening_m = float(payload["opening_mm"]) / 1000.0
        elif "opening_m" in payload:
            opening_m = float(payload["opening_m"])
        else:
            raise ValueError("Pass opening_mm (or opening_m). 0 is closed, 100 mm is fully open.")
        with self.lock:
            return apply_gripper(self.robot, self.model, self.limits, self.bounds, opening_m)

    def grasp(self, _payload=None):
        with self.lock:
            return apply_grasp(self.robot, self.model, self.limits, self.bounds)

    def close(self):
        for camera in self.cameras.values():
            camera.release()
        if self.robot.is_connected:
            self.robot.disconnect()


def make_handler(bridge):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            print(format % args, flush=True)

        def _json(self, code, payload):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            length = int(self.headers.get("Content-Length", "0") or 0)
            if not length:
                return {}
            return json.loads(self.rfile.read(length).decode())

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            try:
                if path == "/health":
                    return self._json(200, {"ok": True})
                if path == "/status":
                    return self._json(200, bridge.status())
                if path.startswith("/snapshot"):
                    which = query.get("cam", ["both"])[0]
                    if path != "/snapshot":
                        which = path.rsplit("/", 1)[-1]
                    data = bridge.snapshot_bytes(which)
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self._json(404, {"error": "unknown path"})
            except Exception as error:
                self._json(500, {"error": str(error)})

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                payload = self._read_json()
                if path == "/nudge":
                    return self._json(200, bridge.nudge(payload))
                if path == "/gripper":
                    return self._json(200, bridge.gripper(payload))
                if path == "/grasp":
                    return self._json(200, bridge.grasp(payload))
                self._json(404, {"error": "unknown path"})
            except Exception as error:
                print(f"POST {path} failed: {error}", flush=True)
                self._json(400, {"error": str(error)})

    return Handler


def cmd_cameras(_args):
    for index, name in list_cameras():
        mark = ""
        if "droidcam" in name.lower():
            mark = "  <- DroidCam"
        elif "realsense" in name.lower() and index == DEFAULT_WRIST_CAMERA:
            mark = "  <- D405 color"
        print(f"{index:2d}  {name}{mark}")


def cmd_snapshot(args):
    index = args.camera if args.camera is not None else droidcam_index()
    image, path = save_snapshot(index, args.output)
    print(f"Camera {index}: {image.shape}; saved {path}")


def cmd_droidcam(args):
    if not DROIDCAM_CLI.exists():
        raise SystemExit(f"Missing {DROIDCAM_CLI}")
    device = f"/dev/video{droidcam_index()}"
    command = [str(DROIDCAM_CLI), "-nocontrols", f"-dev={device}", "-size=640x480"]
    if args.usb:
        command.extend(["ios", str(args.phone_port)])
    else:
        if not args.ip:
            raise SystemExit("Pass --ip PHONE_IP from the DroidCam iPhone app, or --usb.")
        command.extend([args.ip, str(args.phone_port)])
    print("Connecting DroidCam:", " ".join(command), flush=True)
    raise SystemExit(subprocess_run(command))


def subprocess_run(command):
    import subprocess

    return subprocess.call(command)


def cmd_serve(args):
    bounds = parse_bounds(args.bounds)
    cameras = {"phone": args.camera if args.camera is not None else droidcam_index()}
    if args.wrist is not None and args.wrist >= 0:
        cameras["wrist"] = args.wrist
    print("Live session enables the motors and disables torque on exit.", flush=True)
    print("Support the arm, clear the workspace, then type ENABLE.", flush=True)
    if input("Type ENABLE to proceed: ").strip() != "ENABLE":
        return
    print("Connecting motors...", flush=True)
    with b601.teaching_lock():
        robot, model, limits = connect_robot(args.port, bounds)
        bridge = Bridge(cameras, robot, model, limits, bounds)
        try:
            server = ThreadingHTTPServer((HTTP_HOST, args.http_port), make_handler(bridge))
            print(f"Astra bridge on http://{HTTP_HOST}:{args.http_port}", flush=True)
            print(f"Cameras: {cameras}", flush=True)
            print("GET /snapshot  GET /snapshot/phone  GET /snapshot/wrist  GET /status", flush=True)
            print("POST /nudge  POST /gripper  POST /grasp", flush=True)
            print("Ctrl+C ends the session and drops torque.", flush=True)
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopping.", flush=True)
        finally:
            bridge.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("cameras", help="List /dev/video* names.")

    snap = sub.add_parser("snapshot", help="Save one JPEG from DroidCam or another camera.")
    snap.add_argument("--camera", type=int)
    snap.add_argument("--output", type=Path, default=LATEST_JPEG)

    phone = sub.add_parser("droidcam", help="Connect the iPhone DroidCam app to /dev/video6.")
    phone.add_argument("--ip", help="IP shown in the iPhone DroidCam app.")
    phone.add_argument("--usb", action="store_true", help="Use a USB cable via usbmuxd.")
    phone.add_argument("--phone-port", type=int, default=4747)

    live = sub.add_parser("serve", help="ENABLE the arm and serve localhost control for Astra.")
    live.add_argument("--port", default=DEFAULT_ARM)
    live.add_argument("--camera", type=int, help="DroidCam / scene camera index.")
    live.add_argument("--wrist", type=int, default=DEFAULT_WRIST_CAMERA,
                      help="D405 wrist color camera index. Pass -1 to disable.")
    live.add_argument("--bounds", type=float, nargs=6, default=list(DEFAULT_BOUNDS),
                      metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"))
    live.add_argument("--http-port", type=int, default=HTTP_PORT)
    args = parser.parse_args()
    if args.command == "cameras":
        cmd_cameras(args)
    elif args.command == "snapshot":
        cmd_snapshot(args)
    elif args.command == "droidcam":
        cmd_droidcam(args)
    else:
        cmd_serve(args)


if __name__ == "__main__":
    main()
