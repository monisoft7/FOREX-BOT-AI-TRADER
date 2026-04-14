from __future__ import annotations

import os
from dataclasses import dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

import yaml


TIMEFRAME_TO_PANDAS = {
    "M1": "1min",
    "M5": "5min",
    "M15": "15min",
    "M30": "30min",
    "H1": "1h",
    "H4": "4h",
    "D1": "1d",
}

DEFAULT_FEATURE_COLUMNS = [
    "close",
    "returns_1",
    "returns_3",
    "ema20",
    "ema50",
    "ema200",
    "ema20_slope",
    "ema50_slope",
    "rsi",
    "adx",
    "atr",
    "atr_pct",
    "macd",
    "macd_signal",
    "macd_hist",
    "body",
    "upper_wick",
    "lower_wick",
    "body_ratio",
    "range",
    "bullish",
    "bearish",
    "doji",
    "hammer",
    "shooting_star",
    "engulfing_bull",
    "engulfing_bear",
    "inside_bar",
    "outside_bar",
    "trend_bias",
    "momentum_bias",
]


@dataclass
class BrokerConfig:
    provider: str = "mt5"
    terminal_path: str | None = None
    login: int | None = None
    password: str | None = None
    password_env: str = "MT5_PASSWORD"
    server: str | None = None
    magic: int = 26042026
    deviation: int = 20
    comment: str = "AI Forex Bot"


@dataclass
class DataConfig:
    source: str = "csv"
    csv_path: str = "data.csv"
    symbol: str = "EURUSD"
    symbols: list[str] = field(default_factory=list)
    symbol_aliases: list[str] = field(default_factory=list)
    digits: int | None = None
    point: float | None = None
    tick_size: float | None = None
    tick_value: float | None = None
    contract_size: float | None = None
    execution_timeframe: str = "H1"
    trend_timeframes: list[str] = field(default_factory=lambda: ["H4"])
    history_bars: int = 3000
    min_rows_after_features: int = 350


@dataclass
class ModelConfig:
    enabled: bool = True
    horizon_bars: int = 6
    min_train_size: int = 240
    min_samples_per_class: int = 50
    probability_threshold: float = 0.58
    random_state: int = 42
    test_size: float = 0.30
    neutral_zone_atr_multiplier: float = 0.35
    cost_hurdle_multiplier: float = 1.25
    min_target_move_pips: float = 1.5
    use_sample_weights: bool = True
    feature_columns: list[str] = field(default_factory=lambda: DEFAULT_FEATURE_COLUMNS.copy())
    registry_path: str = "logs/model_registry.{symbol}.json"
    artifact_root: str = "logs/model_store"
    inference_version: str | None = None
    drift_monitor_enabled: bool = True
    drift_lookback_rows: int = 120
    max_feature_zscore: float = 3.0
    max_drifted_features: int = 6


@dataclass
class NewsConfig:
    enabled: bool = False
    provider: str = "tradingeconomics"
    api_key: str | None = None
    api_key_env: str = "TRADING_ECONOMICS_API_KEY"
    guest_mode: bool = True
    guest_credentials: str = "guest:guest"
    request_timeout: int = 10
    ignore_environment_proxies: bool = True
    http_proxy: str | None = None
    https_proxy: str | None = None
    cache_minutes: int = 15
    lookahead_minutes: int = 90
    cooldown_minutes: int = 30
    block_high_impact: bool = True
    block_medium_impact: bool = False
    required_for_automated_modes: bool = True
    fail_closed: bool = True
    paper_fail_closed: bool = False
    apply_in_backtest: bool = False
    apply_in_selector: bool = False
    unavailable_penalty_in_paper: float = 0.08
    medium_impact_penalty: float = 0.12
    high_impact_penalty: float = 0.32


@dataclass
class RiskConfig:
    base_risk_per_trade: float = 0.01
    min_risk_per_trade: float = 0.0025
    max_risk_per_trade: float = 0.015
    max_daily_drawdown: float = 0.03
    max_total_drawdown: float = 0.12
    max_consecutive_losses: int = 3
    max_execution_failures_before_pause: int = 3
    trading_pause_minutes_after_execution_failures: int = 30
    execution_abort_if_slippage_exceeds_pips: float | None = None
    partial_take_profit_enabled: bool = True
    partial_take_profit_r_multiple: float = 1.0
    partial_take_profit_fraction: float = 0.5
    min_confidence: float = 0.55
    max_spread_pips: float = 2.5
    atr_stop_multiplier: float = 1.6
    atr_take_profit_multiplier: float = 2.6
    trailing_atr_multiplier: float = 1.4
    break_even_r_multiple: float = 1.0
    max_open_positions: int = 1
    lot_step: float = 0.01
    min_lot: float = 0.01
    max_lot: float = 5.0
    min_stop_to_spread_ratio: float = 3.0
    min_reward_to_risk: float = 1.2


@dataclass
class RuntimeConfig:
    mode: str = "backtest"
    initial_balance: float = 10000.0
    live_enabled: bool = False
    allow_short: bool = True
    session_start_hour: int = 6
    session_end_hour: int = 20
    trace_enabled: bool = True
    trace_file: str | None = None
    use_closed_candle_for_automated_modes: bool = True
    require_live_readiness: bool = True
    live_state_path: str = "logs/live_state.json"
    live_journal_path: str = "logs/live_journal.jsonl"
    signal_audit_path: str = "logs/signal_audit.jsonl"
    execution_analytics_path: str = "logs/execution_analytics.jsonl"
    symbol_memory_path: str = "logs/symbol_memory.json"
    fast_test_enabled: bool = False
    fast_test_history_bars: int | None = None
    paper_symbol_scoped_paths: bool = True
    paper_state_path: str = "logs/paper_state.json"
    paper_journal_path: str = "logs/paper_journal.jsonl"
    paper_report_path: str = "logs/paper_report.json"
    paper_sleep_seconds: float = 60.0


@dataclass
class SessionConfig:
    enabled: bool = True
    timezone: str = "UTC"
    allowed_weekdays: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    windows: list[str] = field(default_factory=lambda: ["london", "new_york", "overlap"])
    custom_hour_ranges: list[str] = field(default_factory=list)
    friday_cutoff_hour: int = 18
    sunday_start_hour: int = 21
    block_rollover_hour: int = 22
    block_rollover_span_hours: int = 1


@dataclass
class BacktestConfig:
    default_spread_pips: float = 1.2
    slippage_pips: float = 0.2
    round_trip_commission_per_lot: float = 7.0
    intrabar_exit_assumption: str = "conservative"


@dataclass
class StrategyConfig:
    min_score_gap: float = 0.20
    min_execution_adx: float = 20.0
    min_higher_tf_adx: float = 20.0
    require_higher_tf_alignment: bool = True
    avoid_doji_entries: bool = True
    min_model_accuracy_for_influence: float = 0.53
    neutralize_model_when_weak: bool = True
    block_opposing_reversal_candle: bool = True
    strong_trend_adx: float = 28.0
    max_entry_extension_atr: float = 1.35
    overbought_rsi: float = 68.0
    oversold_rsi: float = 32.0
    model_agreement_boost: float = 0.04
    model_disagreement_penalty: float = 0.10
    non_decisive_ml_disagreement_penalty_scale: float = 0.65
    borderline_ml_disagreement_penalty_multiplier: float = 1.0
    strong_technical_ml_retention_scale: float = 0.92
    require_bullish_confirmation_for_strong_trend_buys: bool = False


@dataclass
class RegimeConfig:
    enabled: bool = True
    trend_adx_threshold: float = 24.0
    range_adx_threshold: float = 18.0
    compression_atr_pct_threshold: float = 0.0012
    breakout_lookback_bars: int = 20
    breakout_close_buffer_atr: float = 0.10
    degraded_spread_ratio: float = 0.90
    block_degraded: bool = True
    trend_market_quality_multiplier: float = 1.00
    range_market_quality_multiplier: float = 0.85
    breakout_market_quality_multiplier: float = 1.05
    compression_market_quality_multiplier: float = 0.70
    degraded_market_quality_multiplier: float = 0.0
    trend_risk_multiplier: float = 1.00
    range_risk_multiplier: float = 0.90
    breakout_risk_multiplier: float = 1.05
    compression_risk_multiplier: float = 0.75
    degraded_risk_multiplier: float = 0.0


@dataclass
class SymbolMemoryConfig:
    enabled: bool = True
    trade_window: int = 20
    decision_window: int = 40
    min_trades_for_penalty: int = 5
    low_win_rate_threshold: float = 0.40
    low_win_rate_market_multiplier: float = 0.85
    low_win_rate_risk_multiplier: float = 0.80
    warning_loss_streak: int = 2
    warning_loss_streak_market_multiplier: float = 0.80
    warning_loss_streak_risk_multiplier: float = 0.70
    cooldown_loss_streak: int = 3
    cooldown_minutes: int = 30


@dataclass
class SelectorConfig:
    enabled: bool = True
    walk_forward_splits: int = 3
    initial_train_fraction: float = 0.50
    min_test_rows: int = 200
    min_total_trades: int = 12
    min_window_trades: int = 3
    min_passing_windows: int = 2
    min_profit_factor: float = 1.05
    summary_profit_factor_tolerance: float = 0.06
    summary_profit_factor_floor: float = 0.99
    min_model_accuracy: float = 0.52
    max_drawdown: float = 0.08
    min_net_profit: float = 0.0


@dataclass
class LiveReadinessConfig:
    enabled: bool = True
    require_mt5_source: bool = True
    require_news_enabled: bool = True
    require_news_operational: bool = True
    require_model_drift_ok: bool = True
    require_broker_trade_health: bool = False
    broker_trade_health_lookback_days: int = 7
    require_terminal_trade_allowed: bool = True
    require_account_trade_allowed: bool = True
    require_account_trade_expert: bool = True
    require_terminal_connected: bool = True
    block_on_demo_account: bool = False
    warn_on_demo_account: bool = True
    require_positive_margin_free: bool = True
    max_spread_pips: float | None = None
    require_selector_qualification: bool = True
    require_recent_selector_window_pass: bool = True
    require_paper_track_record: bool = True
    require_symbol_specific_paper_track_record: bool = True
    max_paper_report_age_hours: float = 72.0
    min_paper_closed_trades: int = 20
    min_paper_profit_factor: float = 1.1
    min_paper_win_rate: float = 0.45
    min_paper_net_realized_pnl: float = 0.0


@dataclass
class BotConfig:
    broker: BrokerConfig = field(default_factory=BrokerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    news: NewsConfig = field(default_factory=NewsConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    regime: RegimeConfig = field(default_factory=RegimeConfig)
    symbol_memory: SymbolMemoryConfig = field(default_factory=SymbolMemoryConfig)
    selector: SelectorConfig = field(default_factory=SelectorConfig)
    live_readiness: LiveReadinessConfig = field(default_factory=LiveReadinessConfig)
    symbol_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)


def _apply_overrides(target: Any, overrides: dict[str, Any]) -> None:
    for key, value in overrides.items():
        if not hasattr(target, key):
            continue
        current = getattr(target, key)
        if is_dataclass(current) and isinstance(value, dict):
            _apply_overrides(current, value)
            continue
        setattr(target, key, value)


def _normalize_config(config: BotConfig) -> None:
    config.data.execution_timeframe = str(config.data.execution_timeframe).upper()
    config.data.trend_timeframes = [str(tf).upper() for tf in config.data.trend_timeframes]
    config.data.symbol = str(config.data.symbol).upper()
    config.data.symbols = [str(symbol).upper() for symbol in config.data.symbols]
    config.data.symbol_aliases = [str(symbol).upper() for symbol in config.data.symbol_aliases]

    raw_symbol_overrides = config.symbol_overrides if isinstance(config.symbol_overrides, dict) else {}
    config.symbol_overrides = {
        str(symbol).upper(): overrides
        for symbol, overrides in raw_symbol_overrides.items()
        if isinstance(overrides, dict)
    }


def apply_symbol_overrides(config: BotConfig, symbol: str) -> BotConfig:
    _normalize_config(config)
    normalized_symbol = str(symbol).upper()
    config.data.symbol = normalized_symbol

    overrides = config.symbol_overrides.get(normalized_symbol)
    if overrides:
        filtered_overrides = {
            key: value
            for key, value in overrides.items()
            if key != "symbol_overrides"
        }
        _apply_overrides(config, filtered_overrides)
        _normalize_config(config)

    return config


def load_config(config_path: str | Path | None = None) -> BotConfig:
    config = BotConfig()
    if config_path:
        path = Path(config_path)
        if path.exists():
            payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            if isinstance(payload, dict):
                _apply_overrides(config, payload)

    if not config.broker.password and config.broker.password_env:
        config.broker.password = os.getenv(config.broker.password_env)

    if not config.news.api_key and config.news.api_key_env:
        config.news.api_key = os.getenv(config.news.api_key_env)

    _normalize_config(config)
    return config


def timeframe_label_prefix(timeframe: str) -> str:
    return timeframe.lower()
