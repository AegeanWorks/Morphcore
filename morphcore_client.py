#!/usr/bin/env python3
"""Zero-dependency Python client for `morphcore serve` (JSONL protocol)."""
from __future__ import annotations

import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional


class MorphCoreError(RuntimeError):
    """Transport or protocol error from a MorphCore server session."""


def default_binary() -> Path:
    """Locate target/release or target/debug morphcore next to this script."""
    root = Path(__file__).resolve().parent
    name = "morphcore.exe" if sys.platform.startswith("win") else "morphcore"
    release = root / "target" / "release" / name
    if release.exists():
        return release
    return root / "target" / "debug" / name


class MorphCoreClient:
    """Thin JSONL client bound to a running `morphcore serve` process."""

    def __init__(self, proc: subprocess.Popen, timeout: float = 5.0):
        self._proc = proc
        self._timeout = float(timeout)

    def _request(self, payload: dict) -> dict:
        if self._proc.poll() is not None:
            raise MorphCoreError("morphcore serve process is not running")
        encoded = json.dumps(payload, separators=(",", ":"))
        self._proc.stdin.write(encoded + "\n")
        self._proc.stdin.flush()
        reply = self._proc.stdout.readline()
        if not reply:
            raise MorphCoreError("morphcore serve closed stdout unexpectedly")
        data = json.loads(reply)
        if not data.get("ok", False):
            message = data.get("error", "unknown error")
            fix = data.get("fix")
            raise MorphCoreError(f"{message} (fix: {fix})" if fix else str(message))
        return data

    def bind(self, features, target=None) -> dict:
        payload = {"op": "bind", "features": list(features)}
        if target is not None:
            payload["target"] = target
        return self._request(payload)

    def predict(self, x) -> dict:
        return self._request({"op": "predict", "x": list(x)})

    def teach(self, x, y) -> dict:
        return self._request({"op": "teach", "x": list(x), "y": y})

    def teach_batch(self, rows) -> dict:
        return self._request({"op": "teach_batch", "rows": list(rows)})

    def inspect(self) -> dict:
        return self._request({"op": "inspect"})

    def reset(self, seed=None, head_dim=None, recurrent=None) -> dict:
        payload = {"op": "reset"}
        if seed is not None:
            payload["seed"] = int(seed)
        if head_dim is not None:
            payload["head_dim"] = int(head_dim)
        if recurrent is not None:
            payload["recurrent"] = bool(recurrent)
        return self._request(payload)

    def reset_episode(self) -> dict:
        return self._request({"op": "reset_episode"})

    def save(self, path) -> dict:
        return self._request({"op": "save", "path": str(path)})

    def load(self, path) -> dict:
        return self._request({"op": "load", "path": str(path)})

    def quit(self) -> dict:
        return self._request({"op": "quit"})


@contextmanager
def connect(
    binary=None,
    load=None,
    recurrent: bool = False,
    head_dim: Optional[int] = None,
    timeout: float = 5.0,
) -> Iterator[MorphCoreClient]:
    """Start `morphcore serve`, yield a JSONL client, and terminate with a bounded wait."""
    exe = Path(binary) if binary is not None else default_binary()
    if not exe.exists():
        raise MorphCoreError(
            f"morphcore binary not found: {exe}; build with `cargo build --release`"
        )
    args = [str(exe), "serve"]
    if load is not None:
        args += ["--load", str(load)]
    if recurrent:
        args.append("--recurrent")
    if head_dim is not None:
        args += ["--head-dim", str(int(head_dim))]
    proc = subprocess.Popen(
        args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    client = MorphCoreClient(proc, timeout=timeout)
    try:
        yield client
    finally:
        try:
            proc.communicate(timeout=timeout)
        except (subprocess.TimeoutExpired, OSError):
            proc.kill()
            proc.communicate(timeout=timeout)


def _self_test(binary=None) -> int:
    with connect(binary=binary) as mc:
        mc.bind(["temp", "humidity", "load"], "power")
        for t in range(20):
            temp = 20.0 + 0.5 * t
            humidity = 50.0 + 0.4 * t
            load = 5.0 + float(t % 3)
            y = 100.0 + 0.5 * temp - 0.3 * humidity + 2.0 * load
            mc.teach([temp, humidity, load], y)
        pred = mc.predict([35.0, None, 5.0])
        report = mc.inspect()
        mc.reset_episode()
        mc.reset(seed=7, head_dim=2)
        probe = [1.0, -0.5, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0]
        mc.teach(probe, [0.5, -0.25])
        multi = mc.predict(probe)
        print(
            f"y_hat={pred['y_hat']:.4f} head_dim={report['head_dim']} "
            f"y_hat_vec={multi['y_hat_vec']}"
        )
    return 0


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--self-test" not in args:
        print("Usage: python morphcore_client.py --self-test [--binary PATH]")
        return 2
    binary = None
    if "--binary" in args:
        index = args.index("--binary")
        if index + 1 >= len(args):
            print("Missing value for --binary")
            return 2
        binary = args[index + 1]
    try:
        return _self_test(binary)
    except (MorphCoreError, OSError, json.JSONDecodeError) as exc:
        print(f"morphcore_client self-test failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
