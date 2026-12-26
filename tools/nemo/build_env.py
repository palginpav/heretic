# SPDX-License-Identifier: AGPL-3.0-or-later
"""Give the compiler an isolated scratch directory with a recorded deadline."""

import datetime as dt
import os
import signal
import subprocess
import tempfile
from pathlib import Path


def stop(*_):
    raise KeyboardInterrupt


def main():
    root = Path(__file__).resolve().parents[2]
    cache = root / ".cache/nemo"
    if cache.resolve() != cache or Path("/tmp").resolve() != Path("/tmp"):
        raise ValueError("Unexpected build path")
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    with (cache / "build-temporary.log").open("a") as log:
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="heretic-onecat-") as name:
            until = dt.datetime.now().astimezone() + dt.timedelta(minutes=24)
            print(name, "delete by", until.isoformat(), file=log, flush=True)
            (Path(name) / "delete-by").write_text(until.isoformat())
            with subprocess.Popen(
                ["bash", "tools/nemo/build.sh", "--stage"],
                cwd=root,
                env=dict(os.environ, TMPDIR=name, TMP=name, TEMP=name),
                start_new_session=True,
            ) as proc:
                try:
                    code = proc.wait(timeout=1400)
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(7)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
        print("cleanup", name, dt.datetime.now().astimezone().isoformat(), file=log)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
