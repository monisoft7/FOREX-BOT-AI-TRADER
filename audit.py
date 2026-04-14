from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from config import BotConfig
from progress import emit_trace


@dataclass
class SignalAuditRecord:
    timestamp: str
    symbol: str
    timeframe: str | None = None
    model_version: str | None = None
    final_decision: str = "HOLD"
    rejection_reason: str | None = None
    rejection_stage: str | None = None
    reasons: list[str] = field(default_factory=list)
    technical_quality: float | None = None
    ml_quality: float | None = None
    market_quality: float | None = None
    risk_quality: float | None = None
    spread_quality: float | None = None
    regime: str | None = None
    signal_regime: str | None = None
    root_cause: str | None = None
    market_regime: dict[str, Any] = field(default_factory=dict)
    symbol_memory: dict[str, Any] = field(default_factory=dict)
    session_state: dict[str, Any] = field(default_factory=dict)
    selector_state: dict[str, Any] = field(default_factory=dict)
    confidence: float | None = None
    score_gap: float | None = None
    entry_extension_atr: float | None = None
    ml_conflict_class: str | None = None
    ml_decisive_margin: float | None = None
    spread_pips: float | None = None
    has_trade_plan: bool = False
    runtime_status: str | None = None
    signal_action: str | None = None
    execution_analytics: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    trade_plan: dict[str, Any] | None = None


def _safe_value(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _safe_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_safe_value(item) for item in value]
    if isinstance(value, tuple):
        return [_safe_value(item) for item in value]
    if hasattr(value, "item") and callable(getattr(value, "item")):
        try:
            return value.item()
        except Exception:
            return value
    return value


def _format_timestamp(value: Any) -> str:
    if value is None:
        return datetime.now().isoformat(sep=" ")
    try:
        return pd.Timestamp(value).isoformat()
    except Exception:
        return datetime.now().isoformat(sep=" ")


def _normalize_final_decision(signal_action: str | None, final_decision: str | None) -> tuple[str, str | None]:
    normalized = str(final_decision or signal_action or "HOLD").upper()
    if normalized == "MANAGE_OPEN_POSITION":
        return "HOLD", "position_management"
    if normalized not in {"OPEN", "HOLD", "BLOCK"}:
        return normalized, None
    return normalized, None


def _build_selector_state(config: BotConfig, payload: dict[str, Any]) -> dict[str, Any]:
    eligibility = payload.get("eligibility") or {}
    qualification = payload.get("qualification") or {}
    summary = qualification.get("summary") or {}
    selector_state: dict[str, Any] = {
        "enabled": bool(getattr(config.selector, "enabled", False)),
        "qualified": eligibility.get("qualified", summary.get("qualified")),
        "reason": eligibility.get("reason") or summary.get("reason"),
        "summary": summary,
    }
    return selector_state


def _build_summary(
    *,
    symbol: str,
    timeframe: str | None,
    final_decision: str,
    signal_action: str | None,
    root_cause: str | None,
    rejection_stage: str | None,
    rejection_reason: str | None,
    confidence: float | None,
    spread_pips: float | None,
    ml_conflict_class: str | None,
    has_trade_plan: bool,
    runtime_status: str | None,
    symbol_memory_summary: str | None = None,
    execution_summary: str | None = None,
) -> str:
    parts = [symbol]
    if timeframe:
        parts.append(timeframe)
    parts.append(final_decision)
    if signal_action and signal_action != final_decision:
        parts.append(f"signal={signal_action}")
    if confidence is not None:
        parts.append(f"confidence={confidence:.2f}")
    if spread_pips is not None:
        parts.append(f"spread={spread_pips:.2f}")
    parts.append(f"plan={'yes' if has_trade_plan else 'no'}")
    if final_decision in {"HOLD", "BLOCK"} and root_cause:
        parts.append(f"root={root_cause}")
    if root_cause == "conflict_ml_score" and ml_conflict_class:
        parts.append(f"ml_conflict={ml_conflict_class}")
    if final_decision in {"HOLD", "BLOCK"} and rejection_reason:
        stage = rejection_stage or "signal"
        if rejection_reason != root_cause:
            parts.append(f"{stage}={rejection_reason}")
    if symbol_memory_summary:
        parts.append(f"memory={symbol_memory_summary}")
    if execution_summary:
        parts.append(f"exec={execution_summary}")
    if runtime_status:
        parts.append(f"runtime={runtime_status}")
    return " | ".join(parts)


def build_signal_audit_record(
    *,
    config: BotConfig,
    payload: dict[str, Any],
    analysis_timestamp: Any,
    runtime_status: str | None = None,
) -> SignalAuditRecord:
    trade_eligibility = payload.get("trade_eligibility") or {}
    decision = payload.get("decision") or {}
    session_state = payload.get("session") or {}

    signal_action = str(decision.get("action") or trade_eligibility.get("signal_action") or "HOLD")
    final_decision, inherited_stage = _normalize_final_decision(
        signal_action=signal_action,
        final_decision=payload.get("final_decision") or trade_eligibility.get("final_decision"),
    )

    rejection_stage = trade_eligibility.get("rejection_stage") or inherited_stage
    reasons = list(trade_eligibility.get("reasons") or decision.get("reasons") or [])
    rejection_reason = trade_eligibility.get("rejection_reason")
    if final_decision == "HOLD" and rejection_reason is None and reasons:
        rejection_reason = reasons[-1]
    if final_decision == "BLOCK" and rejection_reason is None and reasons:
        rejection_reason = reasons[-1]

    model_version = payload.get("model_version")
    model_version = str(model_version) if model_version is not None else None
    timeframe = payload.get("timeframe") or getattr(config.data, "execution_timeframe", None)
    confidence = decision.get("confidence")
    metadata = decision.get("metadata") or {}
    score_gap = metadata.get("score_gap")
    entry_extension_atr = metadata.get("entry_extension_atr")
    ml_conflict_class = metadata.get("ml_conflict_class")
    ml_decisive_margin = metadata.get("ml_decisive_margin")
    spread_pips = payload.get("analysis_spread_pips")
    has_trade_plan = payload.get("plan") is not None
    trade_plan = payload.get("plan") if has_trade_plan else None
    market_regime = payload.get("market_regime") or {}
    symbol_memory = payload.get("symbol_memory") or trade_eligibility.get("symbol_memory") or {}
    execution_analytics = payload.get("execution_analytics") or []
    if isinstance(execution_analytics, dict):
        execution_analytics = [execution_analytics]

    technical_quality = trade_eligibility.get("technical_quality")
    ml_quality = trade_eligibility.get("ml_quality")
    market_quality = trade_eligibility.get("market_quality")
    risk_quality = trade_eligibility.get("risk_quality")
    spread_quality = trade_eligibility.get("spread_quality")
    signal_regime = decision.get("regime")
    regime = market_regime.get("name") or signal_regime
    root_cause = None
    if final_decision in {"HOLD", "BLOCK"}:
        if rejection_stage in {"technical", "ml", "signal"} and signal_regime and signal_regime != "confirmed":
            root_cause = signal_regime
        elif rejection_reason:
            root_cause = rejection_reason
        elif signal_regime and signal_regime != "confirmed":
            root_cause = signal_regime
    symbol_memory_summary = symbol_memory.get("summary")
    latest_execution_summary = None
    if execution_analytics:
        latest_execution_summary = execution_analytics[-1].get("summary")

    record = SignalAuditRecord(
        timestamp=_format_timestamp(analysis_timestamp),
        symbol=str(payload.get("symbol") or config.data.symbol),
        timeframe=str(timeframe) if timeframe is not None else None,
        model_version=model_version,
        final_decision=final_decision,
        rejection_reason=rejection_reason,
        rejection_stage=rejection_stage,
        reasons=reasons,
        technical_quality=technical_quality,
        ml_quality=ml_quality,
        market_quality=market_quality,
        risk_quality=risk_quality,
        spread_quality=spread_quality,
        regime=regime,
        signal_regime=signal_regime,
        root_cause=root_cause,
        market_regime=_safe_value(market_regime),
        symbol_memory=_safe_value(symbol_memory),
        session_state=_safe_value(session_state),
        selector_state=_safe_value(_build_selector_state(config, payload)),
        confidence=confidence,
        score_gap=score_gap,
        entry_extension_atr=entry_extension_atr,
        ml_conflict_class=str(ml_conflict_class) if ml_conflict_class is not None else None,
        ml_decisive_margin=float(ml_decisive_margin) if ml_decisive_margin is not None else None,
        spread_pips=spread_pips,
        has_trade_plan=bool(has_trade_plan),
        runtime_status=runtime_status,
        signal_action=signal_action,
        execution_analytics=_safe_value(execution_analytics),
        summary=_build_summary(
            symbol=str(payload.get("symbol") or config.data.symbol),
            timeframe=str(timeframe) if timeframe is not None else None,
            final_decision=final_decision,
            signal_action=signal_action,
            root_cause=root_cause,
            rejection_stage=rejection_stage,
            rejection_reason=rejection_reason,
            confidence=float(confidence) if confidence is not None else None,
            spread_pips=float(spread_pips) if spread_pips is not None else None,
            ml_conflict_class=str(ml_conflict_class) if ml_conflict_class is not None else None,
            has_trade_plan=bool(has_trade_plan),
            runtime_status=runtime_status,
            symbol_memory_summary=str(symbol_memory_summary) if symbol_memory_summary else None,
            execution_summary=str(latest_execution_summary) if latest_execution_summary else None,
        ),
        trade_plan=_safe_value(trade_plan) if trade_plan is not None else None,
    )

    return record


def append_signal_audit_record(config: BotConfig, record: SignalAuditRecord) -> str | None:
    path = Path(config.runtime.signal_audit_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(_safe_value(asdict(record)), ensure_ascii=False, default=str)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(payload + "\n")
        return str(path)
    except Exception as exc:
        emit_trace(config, f"signal audit write failed symbol={record.symbol} error={exc}")
        return None


def record_signal_audit(
    config: BotConfig,
    payload: dict[str, Any],
    analysis_timestamp: Any,
    runtime_status: str | None = None,
) -> str | None:
    record = build_signal_audit_record(
        config=config,
        payload=payload,
        analysis_timestamp=analysis_timestamp,
        runtime_status=runtime_status,
    )
    return append_signal_audit_record(config, record)
