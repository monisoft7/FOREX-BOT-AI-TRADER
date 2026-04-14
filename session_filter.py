from __future__ import annotations

from dataclasses import dataclass, field
from zoneinfo import ZoneInfo

import pandas as pd

from config import BotConfig


NAMED_WINDOWS = {
    "tokyo": [(0, 9)],
    "london": [(7, 16)],
    "new_york": [(13, 22)],
    "overlap": [(12, 17)],
}


@dataclass
class SessionGateResult:
    allowed: bool
    reason: str
    matched_windows: list[str] = field(default_factory=list)


def _parse_custom_ranges(ranges: list[str]) -> list[tuple[int, int]]:
    parsed: list[tuple[int, int]] = []
    for item in ranges:
        if "-" not in item:
            continue
        start_text, end_text = item.split("-", 1)
        try:
            start = int(start_text)
            end = int(end_text)
        except ValueError:
            continue
        start = max(0, min(start, 23))
        end = max(0, min(end, 24))
        if start < end:
            parsed.append((start, end))
    return parsed


class TradingSessionFilter:
    def __init__(self, config: BotConfig):
        self.config = config

    def _active_ranges(self) -> list[tuple[int, int, str]]:
        windows: list[tuple[int, int, str]] = []
        for name in self.config.session.windows:
            for start, end in NAMED_WINDOWS.get(name.lower(), []):
                windows.append((start, end, name.lower()))
        for index, (start, end) in enumerate(_parse_custom_ranges(self.config.session.custom_hour_ranges), start=1):
            windows.append((start, end, f"custom_{index}"))
        if not windows:
            windows.append(
                (
                    self.config.runtime.session_start_hour,
                    self.config.runtime.session_end_hour + 1,
                    "runtime_hours",
                )
            )
        return windows

    def evaluate(self, timestamp) -> SessionGateResult:
        if not self.config.session.enabled:
            return SessionGateResult(allowed=True, reason="session filter disabled")

        ts = pd.Timestamp(timestamp)
        if ts.tzinfo is not None and self.config.session.timezone:
            ts = ts.tz_convert(ZoneInfo(self.config.session.timezone))
        weekday = ts.weekday()
        hour = ts.hour

        if weekday not in self.config.session.allowed_weekdays:
            return SessionGateResult(allowed=False, reason=f"weekday {weekday} is blocked")

        if weekday == 6 and hour < self.config.session.sunday_start_hour:
            return SessionGateResult(allowed=False, reason="before Sunday session start")

        if weekday == 4 and hour >= self.config.session.friday_cutoff_hour:
            return SessionGateResult(allowed=False, reason="after Friday cutoff")

        rollover_end = self.config.session.block_rollover_hour + self.config.session.block_rollover_span_hours
        if self.config.session.block_rollover_hour <= hour < rollover_end:
            return SessionGateResult(allowed=False, reason="rollover hour blocked")

        matched: list[str] = []
        for start, end, label in self._active_ranges():
            if start <= hour < end:
                matched.append(label)

        if not matched:
            return SessionGateResult(allowed=False, reason="outside configured trading sessions")

        return SessionGateResult(allowed=True, reason="inside configured trading sessions", matched_windows=matched)
