from __future__ import annotations

from datetime import datetime
from typing import Any

from config import BotConfig
from schemas import MarketSnapshot


def _append_unique(items: list[str], message: str) -> None:
    if message and message not in items:
        items.append(message)


def _news_provider_error_from_payload(payload: dict[str, Any] | None) -> str | None:
    if not payload:
        return None
    news = payload.get("news") or {}
    summary = str(news.get("summary", "") or "")
    if summary.startswith("news provider error:"):
        return summary
    if summary.startswith("news filter is enabled but unavailable"):
        return summary
    return None


def _selector_snapshot_from_payload(payload: dict[str, Any] | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    qualification = (payload or {}).get("qualification") or {}
    summary = qualification.get("summary") or {}
    windows = qualification.get("windows") or []
    return summary, windows


def evaluate_live_readiness(
    config: BotConfig,
    market_snapshot: MarketSnapshot | None,
    account_snapshot: dict[str, Any] | None,
    terminal_snapshot: dict[str, Any] | None,
    managed_positions: list[dict[str, Any]] | None = None,
    paper_report: dict[str, Any] | None = None,
    analysis_payload: dict[str, Any] | None = None,
    broker_trade_health: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not config.live_readiness.enabled:
        return {
            "ready": True,
            "blocking_issues": [],
            "warnings": ["live readiness gate is disabled"],
            "checks": {"enabled": False},
        }

    blocking_issues: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {}
    managed_positions = managed_positions or []

    if config.live_readiness.require_mt5_source:
        checks["mt5_source"] = config.data.source == "mt5"
        if not checks["mt5_source"]:
            blocking_issues.append("live trading requires data.source=mt5")

    if config.live_readiness.require_news_enabled:
        checks["news_enabled"] = bool(config.news.enabled)
        if not checks["news_enabled"]:
            _append_unique(blocking_issues, "news.enabled must be true for live readiness")

    if config.live_readiness.require_news_operational:
        provider_error = _news_provider_error_from_payload(analysis_payload)
        checks["news_operational"] = provider_error is None and analysis_payload is not None
        if analysis_payload is not None:
            news = analysis_payload.get("news") or {}
            checks["news_summary"] = str(news.get("summary", "") or "")
        if provider_error:
            _append_unique(blocking_issues, provider_error)
        elif analysis_payload is None:
            _append_unique(blocking_issues, "analysis payload is unavailable for news readiness checks")

    if config.live_readiness.require_model_drift_ok:
        model_drift = (analysis_payload or {}).get("model_drift")
        checks["model_drift_available"] = bool(model_drift and model_drift.get("available"))
        if model_drift is not None:
            checks["model_drift"] = model_drift
        if model_drift is None:
            _append_unique(blocking_issues, "model drift report is unavailable")
        elif not model_drift.get("available"):
            reason = str(model_drift.get("reason", "") or "").strip()
            if reason:
                _append_unique(blocking_issues, f"model drift report is unavailable: {reason}")
            else:
                _append_unique(blocking_issues, "model drift report is unavailable")
        elif not model_drift.get("ok"):
            _append_unique(
                blocking_issues,
                (
                    "model drift exceeded safety limits "
                    f"(drifted_features={model_drift.get('drifted_features_count')}, "
                    f"max_abs_zscore={model_drift.get('max_abs_zscore')})"
                ),
            )

    if market_snapshot is not None:
        max_spread = config.live_readiness.max_spread_pips
        if max_spread is None:
            max_spread = config.risk.max_spread_pips
        checks["spread_ok"] = float(market_snapshot.spread_pips) <= float(max_spread)
        checks["spread_pips"] = round(float(market_snapshot.spread_pips), 4)
        if not checks["spread_ok"]:
            _append_unique(
                blocking_issues,
                f"current spread {market_snapshot.spread_pips:.2f} pips exceeds readiness limit {max_spread:.2f}"
            )
    else:
        checks["spread_ok"] = False
        _append_unique(blocking_issues, "market snapshot is unavailable")

    if terminal_snapshot is not None:
        if config.live_readiness.require_terminal_connected:
            checks["terminal_connected"] = bool(terminal_snapshot.get("connected"))
            if not checks["terminal_connected"]:
                _append_unique(blocking_issues, "MT5 terminal is not connected")
        if config.live_readiness.require_terminal_trade_allowed:
            checks["terminal_trade_allowed"] = bool(terminal_snapshot.get("trade_allowed"))
            if not checks["terminal_trade_allowed"]:
                _append_unique(blocking_issues, "MT5 terminal trading is disabled")
        checks["terminal_dlls_allowed"] = bool(terminal_snapshot.get("dlls_allowed"))
        if not checks["terminal_dlls_allowed"]:
            _append_unique(blocking_issues, "MT5 terminal DLL permissions are disabled")
        checks["tradeapi_disabled"] = bool(terminal_snapshot.get("tradeapi_disabled"))
        if checks["tradeapi_disabled"]:
            _append_unique(blocking_issues, "MT5 trade API is disabled in terminal settings")
    else:
        _append_unique(blocking_issues, "terminal snapshot is unavailable")

    if account_snapshot is not None:
        if config.live_readiness.require_account_trade_allowed:
            checks["account_trade_allowed"] = bool(account_snapshot.get("trade_allowed"))
            if not checks["account_trade_allowed"]:
                _append_unique(blocking_issues, "account trading is not allowed")
        if config.live_readiness.require_account_trade_expert:
            checks["account_trade_expert"] = bool(account_snapshot.get("trade_expert"))
            if not checks["account_trade_expert"]:
                _append_unique(blocking_issues, "expert advisor trading is disabled on the account")
        if config.live_readiness.require_positive_margin_free:
            margin_free = float(account_snapshot.get("margin_free", 0.0) or 0.0)
            checks["margin_free_positive"] = margin_free > 0
            if not checks["margin_free_positive"]:
                _append_unique(blocking_issues, "margin_free must be positive before live trading")
        server = str(account_snapshot.get("server", "") or "")
        checks["server"] = server
        if "demo" in server.lower():
            if config.live_readiness.block_on_demo_account:
                _append_unique(blocking_issues, "account server appears to be demo")
            elif config.live_readiness.warn_on_demo_account:
                _append_unique(warnings, "account server appears to be demo")
    else:
        _append_unique(blocking_issues, "account snapshot is unavailable")

    checks["managed_positions"] = len(managed_positions)
    if len(managed_positions) > config.risk.max_open_positions:
        _append_unique(blocking_issues, "managed live positions already exceed risk.max_open_positions")

    selector_summary, selector_windows = _selector_snapshot_from_payload(analysis_payload)
    if config.live_readiness.require_selector_qualification:
        checks["selector_qualified"] = bool(selector_summary.get("qualified"))
        checks["selector_summary"] = selector_summary
        if not checks["selector_qualified"]:
            _append_unique(blocking_issues, "walk-forward selector does not qualify the current symbol")
    if config.live_readiness.require_recent_selector_window_pass:
        latest_window = selector_windows[-1] if selector_windows else None
        checks["recent_selector_window_available"] = latest_window is not None
        if latest_window is None:
            _append_unique(blocking_issues, "most recent walk-forward window is unavailable")
        else:
            checks["recent_selector_window_pass"] = bool(latest_window.get("passes"))
            checks["recent_selector_window"] = {
                "window": latest_window.get("window"),
                "trades": latest_window.get("trades"),
                "net_profit": latest_window.get("net_profit"),
                "profit_factor": latest_window.get("profit_factor"),
                "max_drawdown": latest_window.get("max_drawdown"),
                "model_accuracy": latest_window.get("model_accuracy"),
                "passes": latest_window.get("passes"),
            }
            if not checks["recent_selector_window_pass"]:
                _append_unique(blocking_issues, "most recent walk-forward window failed readiness criteria")

    broker_check = evaluate_broker_trade_health(config, account_snapshot, broker_trade_health)
    checks["broker_trade_health"] = broker_check["checks"]
    warnings.extend(broker_check["warnings"])
    if config.live_readiness.require_broker_trade_health:
        blocking_issues.extend(broker_check["blocking_issues"])

    paper_check = evaluate_paper_track_record(config, paper_report)
    checks["paper_track_record"] = paper_check["checks"]
    warnings.extend(paper_check["warnings"])
    if config.live_readiness.require_paper_track_record:
        blocking_issues.extend(paper_check["blocking_issues"])

    blocking_issues = list(dict.fromkeys(blocking_issues))
    warnings = list(dict.fromkeys(warnings))

    return {
        "ready": not blocking_issues,
        "blocking_issues": blocking_issues,
        "warnings": warnings,
        "checks": checks,
    }


def evaluate_broker_trade_health(
    config: BotConfig,
    account_snapshot: dict[str, Any] | None,
    broker_trade_health: dict[str, Any] | None,
) -> dict[str, Any]:
    if not config.live_readiness.require_broker_trade_health:
        return {"checks": {"required": False}, "blocking_issues": [], "warnings": []}

    checks: dict[str, Any] = {"required": True}
    blocking_issues: list[str] = []
    warnings: list[str] = []

    if not broker_trade_health or not broker_trade_health.get("available", True):
        checks["available"] = False
        error_text = ""
        if broker_trade_health:
            error_text = str(broker_trade_health.get("error", "") or "")
        message = "broker trade health is unavailable"
        if error_text:
            message = f"{message}: {error_text}"
        return {
            "checks": checks,
            "blocking_issues": [message],
            "warnings": warnings,
        }

    checks["available"] = True
    checks["lookback_days"] = broker_trade_health.get("lookback_days")
    checks["close_deals"] = int(broker_trade_health.get("close_deals", 0) or 0)
    checks["daily_close_deals"] = int(broker_trade_health.get("daily_close_deals", 0) or 0)
    checks["daily_realized_pnl"] = round(float(broker_trade_health.get("daily_realized_pnl", 0.0) or 0.0), 2)
    checks["consecutive_losses"] = int(broker_trade_health.get("consecutive_losses", 0) or 0)
    checks["last_close_pnl"] = broker_trade_health.get("last_close_pnl")
    checks["last_close_at"] = broker_trade_health.get("last_close_at")

    current_balance = float(account_snapshot.get("balance", 0.0) or 0.0) if account_snapshot else 0.0
    daily_realized_pnl = float(broker_trade_health.get("daily_realized_pnl", 0.0) or 0.0)
    day_start_balance = current_balance - daily_realized_pnl
    checks["day_start_balance"] = round(day_start_balance, 2) if day_start_balance else 0.0

    daily_loss_fraction = 0.0
    if day_start_balance > 0 and daily_realized_pnl < 0:
        daily_loss_fraction = abs(daily_realized_pnl) / day_start_balance
    checks["daily_loss_fraction"] = round(daily_loss_fraction, 4)

    if daily_loss_fraction >= config.risk.max_daily_drawdown:
        blocking_issues.append(
            f"broker-reconciled daily loss {daily_loss_fraction:.2%} exceeds risk.max_daily_drawdown {config.risk.max_daily_drawdown:.2%}"
        )

    consecutive_losses = int(broker_trade_health.get("consecutive_losses", 0) or 0)
    if config.risk.max_consecutive_losses > 0 and consecutive_losses >= config.risk.max_consecutive_losses:
        blocking_issues.append(
            f"broker-reconciled loss streak {consecutive_losses} exceeds allowed maximum {config.risk.max_consecutive_losses}"
        )

    return {
        "checks": checks,
        "blocking_issues": blocking_issues,
        "warnings": warnings,
    }


def evaluate_paper_track_record(config: BotConfig, paper_report: dict[str, Any] | None) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    blocking_issues: list[str] = []
    warnings: list[str] = []

    if not config.live_readiness.require_paper_track_record:
        return {"checks": {"required": False}, "blocking_issues": [], "warnings": []}

    if not paper_report:
        return {
            "checks": {"required": True, "available": False},
            "blocking_issues": ["paper track record is required before live trading"],
            "warnings": [],
        }

    checks["required"] = True
    checks["available"] = True
    generated_at_text = str(paper_report.get("generated_at", "") or "")
    if generated_at_text:
        try:
            generated_at = datetime.fromisoformat(generated_at_text)
            report_age_hours = (datetime.now() - generated_at).total_seconds() / 3600.0
            checks["report_age_hours"] = round(report_age_hours, 2)
            if report_age_hours > config.live_readiness.max_paper_report_age_hours:
                blocking_issues.append(
                    f"paper report is too old ({report_age_hours:.1f}h > {config.live_readiness.max_paper_report_age_hours:.1f}h)"
                )
        except ValueError:
            warnings.append("paper report timestamp is invalid")

    portfolio = paper_report.get("performance", {})
    checks["portfolio"] = {
        "closed_trades": int(portfolio.get("closed_trades", 0) or 0),
        "profit_factor": portfolio.get("profit_factor"),
        "win_rate": portfolio.get("win_rate"),
        "net_realized_pnl": round(float(portfolio.get("net_realized_pnl", 0.0) or 0.0), 2),
    }

    subject = portfolio
    subject_label = "paper track record"
    checks["scope"] = "portfolio"

    if config.live_readiness.require_symbol_specific_paper_track_record:
        checks["scope"] = "symbol"
        checks["symbol"] = config.data.symbol
        symbol_report = (paper_report.get("symbols") or {}).get(config.data.symbol)
        checks["symbol_available"] = symbol_report is not None
        if symbol_report is None:
            return {
                "checks": checks,
                "blocking_issues": [f"paper report does not include current symbol {config.data.symbol}"],
                "warnings": warnings,
            }
        subject = {
            "closed_trades": symbol_report.get("closed_trades", 0),
            "profit_factor": symbol_report.get("profit_factor"),
            "win_rate": symbol_report.get("win_rate"),
            "net_realized_pnl": symbol_report.get("net_realized_pnl", 0.0),
        }
        subject_label = f"paper track record for {config.data.symbol}"

    closed_trades = int(subject.get("closed_trades", 0) or 0)
    profit_factor = subject.get("profit_factor")
    win_rate = subject.get("win_rate")
    net_realized_pnl = float(subject.get("net_realized_pnl", 0.0) or 0.0)

    checks["subject"] = {
        "closed_trades": closed_trades,
        "profit_factor": profit_factor,
        "win_rate": win_rate,
        "net_realized_pnl": round(net_realized_pnl, 2),
    }

    if closed_trades < config.live_readiness.min_paper_closed_trades:
        blocking_issues.append(
            f"{subject_label} closed trades {closed_trades} is below required minimum {config.live_readiness.min_paper_closed_trades}"
        )
    if profit_factor is None or float(profit_factor) < config.live_readiness.min_paper_profit_factor:
        blocking_issues.append(
            f"{subject_label} profit factor {profit_factor} is below required minimum {config.live_readiness.min_paper_profit_factor}"
        )
    if win_rate is None or float(win_rate) < config.live_readiness.min_paper_win_rate:
        blocking_issues.append(
            f"{subject_label} win rate {win_rate} is below required minimum {config.live_readiness.min_paper_win_rate}"
        )
    if net_realized_pnl < config.live_readiness.min_paper_net_realized_pnl:
        blocking_issues.append(
            f"{subject_label} net realized pnl {net_realized_pnl:.2f} is below required minimum {config.live_readiness.min_paper_net_realized_pnl:.2f}"
        )

    return {
        "checks": checks,
        "blocking_issues": blocking_issues,
        "warnings": warnings,
    }
