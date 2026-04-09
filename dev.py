from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
WATCH_SUFFIXES = {".py", ".toml", ".md"}
IGNORE_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    "outputs",
    ".uv-cache",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Voice Clone Studio with automatic restart on file changes."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host interface.")
    parser.add_argument("--port", type=int, default=7860, help="Port to bind.")
    parser.add_argument(
        "--interval",
        type=float,
        default=0.75,
        help="Polling interval in seconds for file changes.",
    )
    return parser.parse_args()


def should_watch(path: Path) -> bool:
    if path.suffix not in WATCH_SUFFIXES:
        return False
    return not any(part in IGNORE_DIRS for part in path.parts)


def snapshot_files() -> dict[Path, tuple[int, int]]:
    snapshot: dict[Path, tuple[int, int]] = {}
    for path in ROOT_DIR.rglob("*"):
        if not path.is_file():
            continue
        if not should_watch(path.relative_to(ROOT_DIR)):
            continue
        stat = path.stat()
        snapshot[path] = (stat.st_mtime_ns, stat.st_size)
    return snapshot


def launch_child(host: str, port: int) -> subprocess.Popen[bytes]:
    cmd = [sys.executable, "app.py", "--host", host, "--port", str(port)]
    print(f"[voiceclone-dev] starting: {' '.join(cmd)}", flush=True)
    return subprocess.Popen(
        cmd,
        cwd=ROOT_DIR,
        start_new_session=True,
    )


def stop_child(process: subprocess.Popen[bytes] | None) -> None:
    if process is None or process.poll() is not None:
        return

    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return

    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        process.wait(timeout=2)


def main() -> None:
    args = parse_args()
    previous_snapshot = snapshot_files()
    child = launch_child(args.host, args.port)

    try:
        while True:
            time.sleep(max(args.interval, 0.2))
            current_snapshot = snapshot_files()
            if current_snapshot == previous_snapshot:
                if child.poll() is not None:
                    print("[voiceclone-dev] app exited, restarting...", flush=True)
                    child = launch_child(args.host, args.port)
                continue

            changed = sorted(
                str(path.relative_to(ROOT_DIR))
                for path in set(current_snapshot) | set(previous_snapshot)
                if current_snapshot.get(path) != previous_snapshot.get(path)
            )
            previous_snapshot = current_snapshot
            print("[voiceclone-dev] change detected:", ", ".join(changed[:6]), flush=True)
            if len(changed) > 6:
                print(f"[voiceclone-dev] ...and {len(changed) - 6} more file(s)", flush=True)
            stop_child(child)
            child = launch_child(args.host, args.port)
    except KeyboardInterrupt:
        print("\n[voiceclone-dev] stopping...", flush=True)
    finally:
        stop_child(child)


if __name__ == "__main__":
    main()
