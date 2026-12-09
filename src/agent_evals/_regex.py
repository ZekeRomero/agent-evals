"""Runs `reply_matches` patterns with a time limit.

Python's regex engine can take effectively forever on some patterns (`(a+)+$`
against thirty a's) and cannot be interrupted from another thread, so patterns
run in a small helper process that is killed and replaced when one overruns.
"""
from __future__ import annotations

import atexit
import json
import queue
import subprocess
import sys
import threading

DEFAULT_TIMEOUT = 2.0   # seconds allowed for one pattern against one reply
_START_TIMEOUT = 30.0   # seconds allowed for the helper process to come up

# The helper: one JSON job per line in, one JSON answer per line out. JSON output is
# ASCII-only by default, so the pipe's encoding never matters.
_WORKER = r"""
import json, re, sys
sys.stdout.write("ready\n"); sys.stdout.flush()
for line in sys.stdin:
    try:
        job = json.loads(line)
        answer = {"found": re.search(job["pattern"], job["text"], re.I | re.S) is not None}
    except Exception as exc:
        answer = {"error": type(exc).__name__ + ": " + str(exc)}
    sys.stdout.write(json.dumps(answer) + "\n"); sys.stdout.flush()
"""


class RegexTimeout(Exception):
    """The pattern did not finish in time."""


class RegexUnavailable(Exception):
    """The helper process could not be started or died."""


class _Worker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen[str] | None = None
        self._answers: queue.Queue[str | None] = queue.Queue()

    def _start(self) -> None:
        try:
            process = subprocess.Popen(
                [sys.executable, "-I", "-S", "-c", _WORKER], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="ascii")
        except (OSError, ValueError, TypeError) as exc:
            raise RegexUnavailable(f"could not start the regex helper process: {exc}") from None
        answers: queue.Queue[str | None] = queue.Queue()

        def pump() -> None:
            try:
                for line in process.stdout:  # type: ignore[union-attr]
                    answers.put(line)
            except (OSError, ValueError):
                pass
            answers.put(None)  # the process has gone

        threading.Thread(target=pump, daemon=True).start()
        self._process, self._answers = process, answers
        try:
            ready = answers.get(timeout=_START_TIMEOUT)
        except queue.Empty:
            ready = None
        if ready is None or ready.strip() != "ready":
            self._stop()
            raise RegexUnavailable("the regex helper process did not start")

    def _stop(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            process.kill()
            process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass
        for stream in (process.stdin, process.stdout):
            try:
                stream.close()  # type: ignore[union-attr]
            except (OSError, ValueError):
                pass

    def search(self, pattern: str, text: str, timeout: float) -> bool:
        with self._lock:
            if self._process is None or self._process.poll() is not None:
                self._stop()
                self._start()
            assert self._process is not None and self._process.stdin is not None
            try:
                self._process.stdin.write(json.dumps({"pattern": pattern, "text": text}) + "\n")
                self._process.stdin.flush()
                line = self._answers.get(timeout=timeout)
            except queue.Empty:
                self._stop()
                raise RegexTimeout() from None
            except (OSError, ValueError) as exc:
                self._stop()
                raise RegexUnavailable(f"the regex helper process failed: {exc}") from None
            if line is None:
                self._stop()
                raise RegexUnavailable("the regex helper process stopped unexpectedly")
            answer = json.loads(line)
            if "error" in answer:
                raise ValueError(answer["error"])
            return bool(answer["found"])

    def close(self) -> None:
        with self._lock:
            self._stop()


_worker = _Worker()
atexit.register(_worker.close)


def search(pattern: str, text: str, timeout: float = DEFAULT_TIMEOUT) -> bool:
    """True if `pattern` is found in `text` (ignoring case, dot matches newlines).

    Raises RegexTimeout when the search runs past `timeout` seconds,
    RegexUnavailable when the helper process can't be used, and ValueError for a
    pattern that does not compile.
    """
    return _worker.search(pattern, text, timeout)
