"""Drive the B601 Astra bridge with OpenAI GPT-6.2 Astra.

Uses a platform.openai.com API key, not a ChatGPT browser login.
Default key file: ~/Documents/CHESS API KEY OPENAI.txt
Override with OPENAI_API_KEY. The arm serve process must already be up.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

from openai import OpenAI

BRIDGE = "http://127.0.0.1:8765"
MODEL = "gpt-6.2-astra"
MAX_ROUNDS = 24
DEFAULT_KEY_FILE = Path.home() / "Documents/CHESS API KEY OPENAI.txt"
INSTRUCTIONS = """You control a Seeed reBot B601-DM tabletop arm.
Phone is a DroidCam scene camera. Wrist is a RealSense D405 on the gripper.
Axes are robot-base meters: +X forward, +Y left, +Z up.
Nudges may be up to 30 mm forward/back (X) and 20 mm left/right (Y) or up/down (Z). Use those full steps when the gap is large; look after every move. Do not guess occluded objects.
+X straightens the elbow. If a nudge fails near a joint limit, do not keep pushing +X; the start pose needs a more bent elbow (elbow_flex more negative). Wrist orientation is held; you cannot fold into a new top-down grasp.
To grab an object, do three separate steps:
1. Open the gripper to 100 mm (10 cm) with gripper(opening_mm=100).
2. Nudge (and look) until the object is between the pads. Do not close yet.
3. Call grasp() to close until the fingers stall on the object. grasp() does not open and does not move the arm.
Do not squeeze by setting opening_mm to 0. After grasp(), check contact. If contact is true, lift with +Z (10 mm is one nudge). If empty or contact is false, do not lift; look and realign.
Use gripper(opening_mm) to open or to release. 0 is closed, 100 is fully open (~0.10 m tip-to-tip).
Stop with finish() when the task is done or unsafe.
Never command large swings; stay over the table."""

TOOLS = [
    {
        "type": "function",
        "name": "look",
        "strict": True,
        "description": "Capture phone and wrist cameras plus the current tool pose.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "type": "function",
        "name": "nudge",
        "strict": True,
        "description": "Move the tool a few millimeters in the robot-base frame.",
        "parameters": {
            "type": "object",
            "properties": {
                "dx_mm": {"type": "number", "description": "Forward positive, millimeters, |dx| <= 30."},
                "dy_mm": {"type": "number", "description": "Left positive, millimeters, |dy| <= 20."},
                "dz_mm": {"type": "number", "description": "Up positive, millimeters, |dz| <= 20."},
            },
            "required": ["dx_mm", "dy_mm", "dz_mm"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "gripper",
        "strict": True,
        "description": "Set fingertip opening in millimeters. Use 100 to open 10 cm before a grasp, or a larger value to release.",
        "parameters": {
            "type": "object",
            "properties": {
                "opening_mm": {
                    "type": "number",
                    "description": "Requested tip-to-tip opening in millimeters (0–100).",
                },
            },
            "required": ["opening_mm"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "grasp",
        "strict": True,
        "description": "Close from the current opening until the fingers stall on an object. Does not open or nudge.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "type": "function",
        "name": "finish",
        "strict": True,
        "description": "Stop the control loop and report the outcome.",
        "parameters": {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
            "additionalProperties": False,
        },
    },
]


def load_api_key(path: Path | None) -> str:
    env = os.environ.get("OPENAI_API_KEY", "").strip()
    if env:
        return env
    key_path = path or DEFAULT_KEY_FILE
    if not key_path.is_file():
        raise SystemExit(
            f"No OPENAI_API_KEY and missing {key_path}. "
            "Put the platform.openai.com secret in that file or export OPENAI_API_KEY."
        )
    key = key_path.read_text(encoding="utf-8").strip().splitlines()[0].strip()
    if not key.startswith("sk-"):
        raise SystemExit(f"{key_path} does not look like an OpenAI API key.")
    return key


def bridge(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        BRIDGE + path,
        data=data,
        method="GET" if payload is None else "POST",
        headers={"Content-Type": "application/json"} if payload is not None else {},
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            body = response.read()
            ctype = response.headers.get("Content-Type", "")
            if "json" in ctype:
                return json.loads(body.decode())
            return body
    except urllib.error.HTTPError as error:
        body = error.read().decode()
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            payload = {"error": body or str(error)}
        if "error" not in payload:
            payload["error"] = str(error)
        print(f"{path} rejected: {payload['error']}", flush=True)
        return payload
    except urllib.error.URLError as error:
        raise SystemExit(
            f"Arm bridge is not reachable at {BRIDGE}{path}: {error}\n"
            "Keep `python tools/b601_astra.py serve ...` running after ENABLE."
        ) from error


def data_url(jpeg_bytes):
    return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode()


def look():
    status = bridge("/status")
    phone = bridge("/snapshot/phone")
    wrist = bridge("/snapshot/wrist")
    return status, phone, wrist


def image_message(text, phone, wrist):
    return {
        "role": "user",
        "content": [
            {"type": "input_text", "text": text},
            {"type": "input_image", "image_url": data_url(phone)},
            {"type": "input_image", "image_url": data_url(wrist)},
        ],
    }


def run_tool(name, arguments):
    if name == "look":
        status, phone, wrist = look()
        return json.dumps(status), phone, wrist
    if name == "nudge":
        payload = {
            "dx": float(arguments["dx_mm"]) / 1000.0,
            "dy": float(arguments["dy_mm"]) / 1000.0,
            "dz": float(arguments["dz_mm"]) / 1000.0,
        }
        return json.dumps(bridge("/nudge", payload)), None, None
    if name == "gripper":
        return json.dumps(bridge("/gripper", {"opening_mm": float(arguments["opening_mm"])})), None, None
    if name == "grasp":
        return json.dumps(bridge("/grasp", {})), None, None
    if name == "finish":
        return json.dumps({"finished": True, "summary": arguments["summary"]}), None, None
    return json.dumps({"error": f"unknown tool {name}"}), None, None


def run(goal, model, key_file):
    client = OpenAI(api_key=load_api_key(key_file))
    health = bridge("/health")
    if not health.get("ok"):
        raise SystemExit(f"Unexpected bridge health: {health}")
    status, phone, wrist = look()
    conversation = [
        image_message(
            f"Task: {goal}\nCurrent pose: {json.dumps(status)}\n"
            "First image is phone/scene. Second image is wrist/D405. Call look after moves.",
            phone,
            wrist,
        )
    ]
    print(f"Pose {status['xyz_m']}  cameras {status['cameras']}", flush=True)

    for _ in range(MAX_ROUNDS):
        response = client.responses.create(
            model=model,
            instructions=INSTRUCTIONS,
            tools=TOOLS,
            input=conversation,
        )
        conversation += response.output
        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            print((response.output_text or "").strip() or "(no tool call and no text)", flush=True)
            return
        for call in calls:
            arguments = json.loads(call.arguments or "{}")
            print(f"{call.name} {arguments}", flush=True)
            output, phone, wrist = run_tool(call.name, arguments)
            conversation.append({"type": "function_call_output", "call_id": call.call_id, "output": output})
            if phone is not None and wrist is not None:
                conversation.append(image_message("Updated phone and wrist views.", phone, wrist))
            if call.name == "finish":
                print(arguments.get("summary", ""), flush=True)
                return
    print("Stopped after the step limit. Support the arm if you are done.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goal", nargs="?", help="What the arm should do.")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--key-file", type=Path, default=DEFAULT_KEY_FILE)
    args = parser.parse_args()
    goal = args.goal or input("Task for the arm: ").strip()
    if not goal:
        raise SystemExit("Pass a task, for example: python tools/b601_openai.py 'look at the table'")
    run(goal, args.model, args.key_file)


if __name__ == "__main__":
    main()
