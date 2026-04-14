from __future__ import annotations

from datetime import timedelta

import pandas as pd
import requests

from config import BotConfig
from progress import emit_trace
from schemas import NewsImpact

_SHARED_NEWS_CACHE: dict[tuple[str, str], dict[str, object]] = {}


def symbol_currencies(symbol: str) -> set[str]:
    symbol = symbol.upper()
    if len(symbol) >= 6 and symbol[:3].isalpha() and symbol[3:6].isalpha():
        return {symbol[:3], symbol[3:6]}
    if symbol.startswith("XAU"):
        return {"USD", "XAU"}
    return {"USD"}


def reset_news_cache() -> None:
    _SHARED_NEWS_CACHE.clear()


class BaseNewsFilter:
    def evaluate(self, timestamp, symbol: str) -> NewsImpact:  # pragma: no cover - interface
        return NewsImpact()


class DisabledNewsFilter(BaseNewsFilter):
    def __init__(self, config: BotConfig):
        self.config = config

    def _strict_mode(self) -> bool:
        if not self.config.news.required_for_automated_modes:
            return False
        if self.config.runtime.mode == "live":
            return self.config.news.fail_closed
        if self.config.runtime.mode == "paper":
            return self.config.news.paper_fail_closed
        return False

    def _warn_or_block(self, message: str) -> NewsImpact:
        if self._strict_mode():
            return NewsImpact(
                penalty=1.0,
                block_entries=True,
                summary=message,
            )
        if self.config.runtime.mode == "paper" and self.config.news.required_for_automated_modes:
            return NewsImpact(
                penalty=self.config.news.unavailable_penalty_in_paper,
                block_entries=False,
                summary=f"{message}; continuing in paper warning mode",
            )
        return NewsImpact(summary=message)

    def evaluate(self, timestamp, symbol: str) -> NewsImpact:
        if (
            self.config.news.enabled
            and self.config.news.required_for_automated_modes
            and self.config.runtime.mode in {"paper", "live"}
        ):
            return self._warn_or_block("news filter is enabled but unavailable")
        return NewsImpact()


class ResearchBypassNewsFilter(BaseNewsFilter):
    def __init__(self, reason: str):
        self.reason = reason

    def evaluate(self, timestamp, symbol: str) -> NewsImpact:
        return NewsImpact(summary=self.reason)


class TradingEconomicsNewsFilter(BaseNewsFilter):
    def __init__(self, config: BotConfig):
        self.config = config
        credentials = config.news.api_key
        if not credentials and config.news.guest_mode:
            credentials = config.news.guest_credentials
        self._cache_key = (config.news.provider, credentials or "unavailable")

    def _cache_state(self) -> dict[str, object]:
        if self._cache_key not in _SHARED_NEWS_CACHE:
            _SHARED_NEWS_CACHE[self._cache_key] = {
                "payload": None,
                "cached_at": None,
                "error": None,
                "error_at": None,
            }
        return _SHARED_NEWS_CACHE[self._cache_key]

    def _strict_mode(self) -> bool:
        if not self.config.news.required_for_automated_modes:
            return False
        if self.config.runtime.mode == "live":
            return self.config.news.fail_closed
        if self.config.runtime.mode == "paper":
            return self.config.news.paper_fail_closed
        return False

    def _has_recent_error(self) -> bool:
        error_at = self._cache_state().get("error_at")
        if error_at is None:
            return False
        age_minutes = (pd.Timestamp.utcnow().tz_localize(None) - error_at).total_seconds() / 60.0
        return age_minutes <= self.config.news.cache_minutes

    def _fail_or_warn(self, message: str) -> NewsImpact:
        if self._strict_mode():
            return NewsImpact(penalty=1.0, block_entries=True, summary=message)
        if self.config.runtime.mode == "paper" and self.config.news.required_for_automated_modes:
            return NewsImpact(
                penalty=self.config.news.unavailable_penalty_in_paper,
                block_entries=False,
                summary=f"{message}; continuing in paper warning mode",
            )
        return NewsImpact(summary=message)

    def _fetch_payload(self) -> list[dict]:
        now = pd.Timestamp.utcnow().tz_localize(None)
        cache_state = self._cache_state()
        cached_payload = cache_state.get("payload")
        cached_at = cache_state.get("cached_at")
        cached_error = cache_state.get("error")
        if cached_payload is not None and cached_at is not None:
            age_minutes = (now - cached_at).total_seconds() / 60.0
            if age_minutes <= self.config.news.cache_minutes:
                return cached_payload
        if cached_error and self._has_recent_error():
            raise RuntimeError(str(cached_error))

        credentials = self.config.news.api_key
        if not credentials and self.config.news.guest_mode:
            credentials = self.config.news.guest_credentials
        if not credentials:
            raise RuntimeError("news credentials are unavailable")

        emit_trace(self.config, "news fetch start provider=tradingeconomics")
        try:
            session = requests.Session()
            session.trust_env = not self.config.news.ignore_environment_proxies
            proxies = {}
            if self.config.news.http_proxy:
                proxies["http"] = self.config.news.http_proxy
            if self.config.news.https_proxy:
                proxies["https"] = self.config.news.https_proxy

            response = session.get(
                "https://api.tradingeconomics.com/calendar",
                params={"c": credentials},
                timeout=self.config.news.request_timeout,
                proxies=proxies or None,
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            cache_state["error"] = str(exc)
            cache_state["error_at"] = now
            emit_trace(self.config, f"news fetch failed cached error={exc}")
            raise

        cache_state["payload"] = payload
        cache_state["cached_at"] = now
        cache_state["error"] = None
        cache_state["error_at"] = None
        emit_trace(self.config, f"news fetch done provider=tradingeconomics events={len(payload)}")
        return payload

    def evaluate(self, timestamp, symbol: str) -> NewsImpact:
        if not self.config.news.api_key and not self.config.news.guest_mode:
            return self._fail_or_warn("news API key is missing and guest mode is disabled")

        current_time = pd.Timestamp(timestamp)
        start = current_time - timedelta(minutes=self.config.news.cooldown_minutes)
        end = current_time + timedelta(minutes=self.config.news.lookahead_minutes)

        try:
            payload = self._fetch_payload()
        except Exception as exc:
            return self._fail_or_warn(f"news provider error: {exc}")

        relevant_events = []
        penalty = 0.0
        block_entries = False
        watched = symbol_currencies(symbol)

        for event in payload:
            event_currency = str(event.get("Currency") or "").upper()
            if event_currency and event_currency not in watched:
                continue

            event_time = pd.to_datetime(event.get("Date"), utc=True, errors="coerce")
            if pd.isna(event_time):
                continue
            event_time = event_time.tz_convert(None)
            if not (start <= event_time <= end):
                continue

            importance = int(event.get("Importance") or 0)
            title = str(event.get("Event") or event.get("Category") or "economic event")
            relevant_events.append(
                {
                    "time": event_time.isoformat(),
                    "currency": event_currency,
                    "importance": importance,
                    "event": title,
                }
            )

            if importance >= 3:
                penalty = max(penalty, self.config.news.high_impact_penalty)
                if self.config.news.block_high_impact and event_time >= current_time:
                    block_entries = True
            elif importance == 2:
                penalty = max(penalty, self.config.news.medium_impact_penalty)
                if self.config.news.block_medium_impact and event_time >= current_time:
                    block_entries = True

        if not relevant_events:
            return NewsImpact(summary="no relevant scheduled news in the active window")

        titles = ", ".join(item["event"] for item in relevant_events[:3])
        summary = f"relevant news window: {titles}"
        return NewsImpact(
            penalty=penalty,
            block_entries=block_entries,
            summary=summary,
            events=relevant_events,
        )


def build_news_filter(config: BotConfig, purpose: str = "signal") -> BaseNewsFilter:
    if purpose == "backtest" and not config.news.apply_in_backtest:
        return ResearchBypassNewsFilter("news filter bypassed during backtest research")
    if purpose == "selector" and not config.news.apply_in_selector:
        return ResearchBypassNewsFilter("news filter bypassed during walk-forward qualification")
    if not config.news.enabled:
        return DisabledNewsFilter(config)
    if config.news.provider == "tradingeconomics":
        return TradingEconomicsNewsFilter(config)
    return DisabledNewsFilter(config)
