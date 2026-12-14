"""Start a local production build, or reopen an existing Stockie-PY session."""

import json
import os
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "apps" / "web"
URL = "http://127.0.0.1:3210"
API = "http://127.0.0.1:8765"
NODE_HINT = ROOT / ".venv" / "stockie-node.txt"


def running(url):
    try:
        with urlopen(url, timeout=1) as response:
            return json.load(response)["info"]["title"] == "Stockie-PY"
    except (OSError, KeyError, ValueError):
        return False


def web_running():
    try:
        with urlopen(URL, timeout=1) as response:
            return b"Stockie PY" in response.read(32768)
    except OSError:
        return False


def node_path():
    node = shutil.which("node")
    if node:
        return node
    if NODE_HINT.exists():
        path = Path(NODE_HINT.read_text(encoding="utf-8-sig").strip())
        if path.is_file():
            return str(path)
    sys.exit("Install Node.js 24 and make sure node is on PATH.")


def main():
    children = []
    os.environ["NEXT_TELEMETRY_DISABLED"] = "1"
    try:
        if not running(API + "/openapi.json"):
            children.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "uvicorn",
                        "main:app",
                        "--app-dir",
                        "apps/api",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        "8765",
                        "--no-access-log",
                    ],
                    cwd=ROOT,
                )
            )
        if not web_running():
            node = node_path()
            next_cli = "node_modules/next/dist/bin/next"
            if not (WEB / next_cli).exists():
                sys.exit("Run pnpm install in apps/web first.")
            if not (WEB / ".next" / "BUILD_ID").exists():
                subprocess.run(
                    [node, next_cli, "build", "--webpack"], cwd=WEB, check=True
                )
            children.append(
                subprocess.Popen(
                    [node, next_cli, "start", "-H", "127.0.0.1", "-p", "3210"], cwd=WEB
                )
            )
        for _ in range(60):
            if any(child.poll() is not None for child in children):
                sys.exit("Unable to start Stockie-PY. Check ports 3210 and 8765.")
            if running(API + "/openapi.json") and web_running():
                break
            time.sleep(0.5)
        else:
            sys.exit("Startup timed out.")
        print("Stockie-PY is ready at", URL, flush=True)
        if "--no-browser" not in sys.argv:
            webbrowser.open(URL)
        if children:
            print("Keep this window open. Press Ctrl+C here to stop.", flush=True)
            while all(child.poll() is None for child in children):
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=10)


if __name__ == "__main__":
    main()
