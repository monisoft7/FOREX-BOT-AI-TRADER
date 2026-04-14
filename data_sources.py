from __future__ import annotations

from pathlib import Path

import pandas as pd

from broker_symbols import resolve_mt5_symbol_name
from config import BotConfig, TIMEFRAME_TO_PANDAS
from progress import emit_trace

try:
    import MetaTrader5 as mt5
except Exception:  # pragma: no cover - environment dependent
    mt5 = None


MT5_TIMEFRAMES = {
    "M1": getattr(mt5, "TIMEFRAME_M1", None),
    "M5": getattr(mt5, "TIMEFRAME_M5", None),
    "M15": getattr(mt5, "TIMEFRAME_M15", None),
    "M30": getattr(mt5, "TIMEFRAME_M30", None),
    "H1": getattr(mt5, "TIMEFRAME_H1", None),
    "H4": getattr(mt5, "TIMEFRAME_H4", None),
    "D1": getattr(mt5, "TIMEFRAME_D1", None),
}


def normalize_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    renamed = {column: column.lower() for column in data.columns}
    data = data.rename(columns=renamed)

    if "datetime" not in data.columns:
        for candidate in ("time", "date"):
            if candidate in data.columns:
                data = data.rename(columns={candidate: "datetime"})
                break

    required = {"datetime", "open", "high", "low", "close"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing OHLC columns: {sorted(missing)}")

    data["datetime"] = pd.to_datetime(data["datetime"], utc=False)
    data = data.sort_values("datetime").drop_duplicates("datetime")
    return data.reset_index(drop=True)


def load_csv_data(path: str | Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    return normalize_ohlc(data)


def resample_ohlc(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    rule = TIMEFRAME_TO_PANDAS[timeframe]
    resampled = (
        df.set_index("datetime")
        .resample(rule)
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
            }
        )
        .dropna()
        .reset_index()
    )
    return normalize_ohlc(resampled)


def _initialize_mt5(config: BotConfig) -> None:
    if mt5 is None:
        raise RuntimeError("MetaTrader5 package is not available in this environment")

    kwargs = {}
    if config.broker.terminal_path:
        kwargs["path"] = config.broker.terminal_path
    if config.broker.login:
        kwargs["login"] = config.broker.login
    if config.broker.password:
        kwargs["password"] = config.broker.password
    if config.broker.server:
        kwargs["server"] = config.broker.server

    if not mt5.initialize(**kwargs):
        raise RuntimeError(f"MetaTrader5 initialize failed: {mt5.last_error()}")


def _mt5_status_snapshot() -> dict[str, object]:
    terminal = mt5.terminal_info() if mt5 is not None else None
    account = mt5.account_info() if mt5 is not None else None
    return {
        "terminal_connected": bool(getattr(terminal, "connected", False)) if terminal is not None else None,
        "trade_allowed": bool(getattr(terminal, "trade_allowed", False)) if terminal is not None else None,
        "account_login": int(getattr(account, "login", 0) or 0) if account is not None else None,
    }


def _copy_rates_from_pos_with_retry(
    config: BotConfig,
    requested_symbol: str,
    resolved_symbol: str,
    timeframe: str,
    symbol_info,
) -> object:
    timeframe_id = MT5_TIMEFRAMES[timeframe]
    last_failure: str | None = None

    for attempt in range(2):
        rates = mt5.copy_rates_from_pos(
            resolved_symbol,
            timeframe_id,
            0,
            config.data.history_bars,
        )
        if rates is not None:
            return rates

        last_failure = str(mt5.last_error())
        status = _mt5_status_snapshot()
        emit_trace(
            config,
            (
                "MT5 fetch failed "
                f"requested={requested_symbol} resolved={resolved_symbol} timeframe={timeframe} "
                f"attempt={attempt + 1} last_error={last_failure} "
                f"terminal_connected={status['terminal_connected']} trade_allowed={status['trade_allowed']} "
                f"account_login={status['account_login']} visible={getattr(symbol_info, 'visible', None)}"
            ),
        )

        if attempt == 0:
            mt5.shutdown()
            _initialize_mt5(config)
            symbol_info = mt5.symbol_info(resolved_symbol)
            if symbol_info is None or not mt5.symbol_select(resolved_symbol, True):
                break

    raise RuntimeError(
        f"MetaTrader5 copy_rates_from_pos failed for requested={requested_symbol} resolved={resolved_symbol}/{timeframe}: "
        f"{last_failure}. Open the symbol in Market Watch, load chart history in the terminal, and verify the broker provides this timeframe."
    )


def load_mt5_data(config: BotConfig, timeframe: str) -> pd.DataFrame:
    requested_symbol = config.data.symbol
    emit_trace(config, f"MT5 fetch start symbol={requested_symbol} timeframe={timeframe} bars={config.data.history_bars}")
    _initialize_mt5(config)
    try:
        resolved_symbol = resolve_mt5_symbol_name(mt5, requested_symbol, config.data.symbol_aliases)
        if resolved_symbol != requested_symbol:
            emit_trace(config, f"resolved broker symbol alias requested={requested_symbol} actual={resolved_symbol}")
            config.data.symbol = resolved_symbol
        symbol_info = mt5.symbol_info(resolved_symbol)
        if symbol_info is None:
            raise RuntimeError(f"MetaTrader5 symbol_info failed for requested={requested_symbol} resolved={resolved_symbol}: {mt5.last_error()}")
        if not mt5.symbol_select(resolved_symbol, True):
            raise RuntimeError(f"MetaTrader5 symbol_select failed for requested={requested_symbol} resolved={resolved_symbol}: {mt5.last_error()}")
        config.data.digits = int(getattr(symbol_info, "digits", 0) or 0)
        config.data.point = float(getattr(symbol_info, "point", 0.0) or 0.0)
        config.data.tick_size = float(getattr(symbol_info, "trade_tick_size", 0.0) or 0.0)
        config.data.tick_value = float(getattr(symbol_info, "trade_tick_value", 0.0) or 0.0)
        config.data.contract_size = float(getattr(symbol_info, "trade_contract_size", 0.0) or 0.0)

        rates = _copy_rates_from_pos_with_retry(
            config,
            requested_symbol=requested_symbol,
            resolved_symbol=resolved_symbol,
            timeframe=timeframe,
            symbol_info=symbol_info,
        )
        data = pd.DataFrame(rates)
        data["datetime"] = pd.to_datetime(data["time"], unit="s")
        emit_trace(config, f"MT5 fetch done symbol={config.data.symbol} timeframe={timeframe} rows={len(data)}")
        return normalize_ohlc(data)
    finally:
        mt5.shutdown()


def load_multi_timeframe_data(config: BotConfig) -> dict[str, pd.DataFrame]:
    timeframes = [config.data.execution_timeframe, *config.data.trend_timeframes]
    unique_timeframes = list(dict.fromkeys(timeframes))

    if config.data.source == "mt5":
        return {timeframe: load_mt5_data(config, timeframe) for timeframe in unique_timeframes}

    base = load_csv_data(config.data.csv_path)
    frames = {config.data.execution_timeframe: base}
    for timeframe in config.data.trend_timeframes:
        frames[timeframe] = resample_ohlc(base, timeframe)
    return frames
