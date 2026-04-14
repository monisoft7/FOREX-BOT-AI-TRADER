from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path


def emit_trace(config, message: str) -> None:
    runtime = getattr(config, "runtime", None)
    if runtime is None or not getattr(runtime, "trace_enabled", False):
        return
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[TRACE {timestamp}] {message}"
    print(line, file=sys.stderr, flush=True)

    trace_file = getattr(runtime, "trace_file", None)
    if trace_file:
        path = Path(trace_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
