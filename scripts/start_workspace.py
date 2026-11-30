"""Double-click launcher support: start the workspace and open it when ready."""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from contextlib import suppress
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def workspace_health(url):
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=1) as response:
            data = json.load(response)
        if isinstance(data, dict) and data.get("status") == "ready" and data.get("service") == "ChangeGuard Workspace":
            return data
    except (OSError, ValueError, urllib.error.URLError):
        pass
    return None


def is_workspace(url):
    return workspace_health(url) is not None


def current_identity():
    sys.path.insert(0, str(ROOT))
    from app.runtime_identity import source_identity
    return source_identity(ROOT)


def stop_server(server):
    if server.poll() is not None:
        return
    try:
        if os.name == "nt":
            server.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(server.pid, signal.SIGINT)
        server.wait(timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(server.pid), "/T", "/F"], capture_output=True)
        else:
            with suppress(ProcessLookupError):
                os.killpg(server.pid, signal.SIGKILL)
        server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--no-browser", action="store_true", help="Start without opening a browser")
    args = parser.parse_args()
    if sys.version_info < (3, 10):  # noqa: UP036 -- Bootstrap can be run with an unsupported interpreter.
        print("ChangeGuard requires Python 3.10 or newer.", flush=True)
        return 1
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    url = f"http://127.0.0.1:{args.port}"
    existing = workspace_health(url)
    if existing:
        if existing.get("runtime_id") != current_identity() or existing.get("project_root") != str(ROOT):
            print("A different or older ChangeGuard server is already using this port.", flush=True)
            print("Stop its console with Ctrl+C, then double-click Start_ChangeGuard.bat again.", flush=True)
            print("Your saved jobs will be retained. Use --port 8502 to start separately.", flush=True)
            return 1
        print(f"ChangeGuard is already running: {url}", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        return 0
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", args.port))
        except OSError:
            print(f"Port {args.port} is occupied. Run Start_ChangeGuard.bat --port 8502 to use another port.", flush=True)
            return 1
    required = ("fastapi", "uvicorn", "pydantic", "yaml", "numpy", "pandas", "sklearn", "joblib", "datasets", "matplotlib")
    if any(find_spec(name) is None for name in required):
        print("Installing missing ChangeGuard dependencies. First startup needs internet access.", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-e", ".[ui,evaluation]"], cwd=ROOT, check=True)
    server = subprocess.Popen(
        [sys.executable, "-m", "app.main", "--host", "127.0.0.1", "--port", str(args.port)],
        cwd=ROOT,
        start_new_session=os.name != "nt",
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )
    try:
        deadline = time.monotonic() + 60
        while server.poll() is None:
            if is_workspace(url):
                print(f"ChangeGuard is ready: {url}", flush=True)
                if not args.no_browser and not webbrowser.open(url):
                    print(f"Open {url} in your browser.", flush=True)
                # Keep returning to Python so Windows can dispatch Ctrl+C/Break.
                # An unbounded wait can otherwise postpone the signal handler.
                while server.poll() is None:
                    time.sleep(0.3)
                return server.returncode
            if time.monotonic() >= deadline:
                print("The server did not become ready within 60 seconds. Review the startup log above.", flush=True)
                return 1
            time.sleep(0.3)
        return server.returncode or 1
    finally:
        stop_server(server)


if __name__ == "__main__":
    if os.name == "nt":
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nChangeGuard stopped.", flush=True)
        raise SystemExit(0) from None
    except (OSError, subprocess.SubprocessError) as error:
        print(f"Could not start ChangeGuard: {error}", flush=True)
        raise SystemExit(1) from None
