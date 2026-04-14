from __future__ import annotations

import time
from dataclasses import asdict

import pandas as pd

from broker_health import summarize_trade_health
from broker_symbols import resolve_mt5_symbol_name
from config import BotConfig
from risk_manager import infer_pip_size
from schemas import MarketSnapshot, TradePlan

try:
    import MetaTrader5 as mt5
except Exception:  # pragma: no cover - environment dependent
    mt5 = None


class MT5Executor:
    def __init__(self, config: BotConfig):
        self.config = config
        self._connected = False

    def _connect(self) -> None:
        if mt5 is None:
            raise RuntimeError("MetaTrader5 package is not available")

        kwargs = {}
        if self.config.broker.terminal_path:
            kwargs["path"] = self.config.broker.terminal_path
        if self.config.broker.login:
            kwargs["login"] = self.config.broker.login
        if self.config.broker.password:
            kwargs["password"] = self.config.broker.password
        if self.config.broker.server:
            kwargs["server"] = self.config.broker.server

        if not mt5.initialize(**kwargs):
            raise RuntimeError(f"MetaTrader5 initialize failed: {mt5.last_error()}")
        self._connected = True

    def _ensure_symbol(self, symbol: str):
        self._connect()
        resolved_symbol = resolve_mt5_symbol_name(mt5, symbol, self.config.data.symbol_aliases)
        if resolved_symbol != symbol:
            self.config.data.symbol = resolved_symbol
            symbol = resolved_symbol
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            raise RuntimeError(f"Symbol {symbol} not found in MetaTrader5")
        if not symbol_info.visible:
            if not mt5.symbol_select(symbol, True):
                raise RuntimeError(f"MetaTrader5 symbol_select failed for {symbol}: {mt5.last_error()}")
        return symbol_info

    def _validate_order_check(self, check) -> None:
        retcode = int(getattr(check, "retcode", 0) or 0)
        if retcode != 0:
            comment = getattr(check, "comment", "") or ""
            raise RuntimeError(f"MetaTrader5 order_check rejected request: retcode={retcode} comment={comment}")

    def _success_retcodes(self) -> set[int]:
        return {
            int(getattr(mt5, "TRADE_RETCODE_PLACED", 10008)),
            int(getattr(mt5, "TRADE_RETCODE_DONE", 10009)),
            int(getattr(mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010)),
            int(getattr(mt5, "TRADE_RETCODE_NO_CHANGES", 10025)),
        }

    def _validate_trade_result(self, result, action_label: str) -> None:
        retcode = int(getattr(result, "retcode", 0) or 0)
        if retcode not in self._success_retcodes():
            comment = getattr(result, "comment", "") or ""
            raise RuntimeError(
                f"MetaTrader5 {action_label} failed: retcode={retcode} comment={comment} last_error={mt5.last_error()}"
            )

    def _max_live_slippage_pips(self) -> float | None:
        raw_value = getattr(self.config.risk, "execution_abort_if_slippage_exceeds_pips", None)
        if raw_value in (None, ""):
            return None
        try:
            value = float(raw_value)
        except Exception:
            return None
        return value if value > 0 else None

    def _resolve_fill_slippage_pips(
        self,
        *,
        symbol: str,
        symbol_info,
        side: str,
        requested_price: float,
        filled_price: float,
    ) -> float | None:
        point = float(getattr(symbol_info, "point", 0.0) or 0.0)
        digits = int(getattr(symbol_info, "digits", 0) or 0)
        pip_size = infer_pip_size(symbol, point=point, digits=digits)
        if pip_size <= 0:
            return None

        normalized_side = str(side).upper()
        if normalized_side == "BUY":
            adverse_price_delta = filled_price - requested_price
        elif normalized_side == "SELL":
            adverse_price_delta = requested_price - filled_price
        else:
            return None
        return adverse_price_delta / pip_size

    def _emergency_flatten_symbol_position(self, symbol: str) -> dict:
        normalized_symbol = self.config.data.symbol
        last_error: RuntimeError | None = None

        for attempt in range(2):
            managed_positions = self.list_managed_positions(symbol)
            live_position = next(
                (
                    position
                    for position in managed_positions
                    if str(position.get("symbol", "") or "").upper() == str(normalized_symbol).upper()
                ),
                None,
            )
            if live_position is not None:
                market = self.get_market_snapshot(symbol)
                return self.close_position_partial(
                    symbol=symbol,
                    ticket=int(live_position["ticket"]),
                    volume=float(live_position["volume"]),
                    position_action=str(live_position["action"]),
                    market=market,
                )
            last_error = RuntimeError("managed position was not visible for emergency close")
            if attempt == 0:
                time.sleep(0.2)

        raise last_error or RuntimeError("emergency close failed")

    def _enforce_fill_slippage_guard(
        self,
        *,
        symbol: str,
        symbol_info,
        side: str,
        request: dict,
        result_payload: dict,
    ) -> None:
        max_slippage_pips = self._max_live_slippage_pips()
        if max_slippage_pips is None:
            return

        requested_price = float(request.get("price", 0.0) or 0.0)
        filled_price = float(result_payload.get("price", 0.0) or 0.0)
        if requested_price <= 0 or filled_price <= 0:
            return

        slippage_pips = self._resolve_fill_slippage_pips(
            symbol=symbol,
            symbol_info=symbol_info,
            side=side,
            requested_price=requested_price,
            filled_price=filled_price,
        )
        if slippage_pips is None or slippage_pips <= max_slippage_pips:
            return

        try:
            close_payload = self._emergency_flatten_symbol_position(symbol)
        except Exception as exc:
            raise RuntimeError(
                (
                    f"MetaTrader5 fill slippage {slippage_pips:.2f} pips exceeds configured maximum "
                    f"{max_slippage_pips:.2f}; emergency close failed: {exc}"
                )
            ) from exc

        close_result = close_payload.get("result", {})
        close_ticket = close_result.get("order") or close_result.get("deal") or close_payload.get("request", {}).get("position")
        raise RuntimeError(
            (
                f"MetaTrader5 fill slippage {slippage_pips:.2f} pips exceeds configured maximum "
                f"{max_slippage_pips:.2f}; position was flattened immediately via ticket {close_ticket}"
            )
        )

    def get_market_snapshot(self, symbol: str) -> MarketSnapshot:
        symbol_info = self._ensure_symbol(symbol)
        symbol = self.config.data.symbol

        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            raise RuntimeError(f"Could not get current tick for {symbol}")

        point = float(getattr(symbol_info, "point", 0.0) or 0.0)
        digits = int(getattr(symbol_info, "digits", 0) or 0)
        pip_size = infer_pip_size(symbol, point=point, digits=digits)
        spread_price = max(float(tick.ask) - float(tick.bid), 0.0)
        spread_pips = spread_price / pip_size if pip_size > 0 else 0.0

        return MarketSnapshot(
            symbol=symbol,
            bid=float(tick.bid),
            ask=float(tick.ask),
            spread_pips=float(spread_pips),
            point=point or None,
            digits=digits,
            tick_size=float(getattr(symbol_info, "trade_tick_size", 0.0) or 0.0) or None,
            tick_value=float(getattr(symbol_info, "trade_tick_value", 0.0) or 0.0) or None,
            contract_size=float(getattr(symbol_info, "trade_contract_size", 0.0) or 0.0) or None,
            volume_min=float(getattr(symbol_info, "volume_min", 0.0) or 0.0) or None,
            volume_max=float(getattr(symbol_info, "volume_max", 0.0) or 0.0) or None,
            volume_step=float(getattr(symbol_info, "volume_step", 0.0) or 0.0) or None,
            trade_stops_level_points=int(getattr(symbol_info, "trade_stops_level", 0) or 0),
            trade_freeze_level_points=int(getattr(symbol_info, "trade_freeze_level", 0) or 0),
        )

    def get_account_snapshot(self) -> dict:
        self._connect()
        account = mt5.account_info()
        if account is None:
            raise RuntimeError(f"MetaTrader5 account_info failed: {mt5.last_error()}")
        return account._asdict()

    def get_terminal_snapshot(self) -> dict:
        self._connect()
        terminal = mt5.terminal_info()
        if terminal is None:
            raise RuntimeError(f"MetaTrader5 terminal_info failed: {mt5.last_error()}")
        return terminal._asdict()

    def list_managed_positions(self, symbol: str | None = None) -> list[dict]:
        self._connect()
        resolved_symbol = None
        if symbol:
            self._ensure_symbol(symbol)
            resolved_symbol = self.config.data.symbol
        raw_positions = mt5.positions_get(symbol=resolved_symbol) if resolved_symbol else mt5.positions_get()
        if raw_positions is None:
            return []

        managed_positions: list[dict] = []
        for position in raw_positions:
            if int(getattr(position, "magic", 0) or 0) != int(self.config.broker.magic):
                continue
            action = "BUY" if int(getattr(position, "type", 0)) == getattr(mt5, "POSITION_TYPE_BUY", 0) else "SELL"
            managed_positions.append(
                {
                    "ticket": int(getattr(position, "ticket", 0) or 0),
                    "symbol": str(getattr(position, "symbol", "") or resolved_symbol or ""),
                    "action": action,
                    "volume": float(getattr(position, "volume", 0.0) or 0.0),
                    "price_open": float(getattr(position, "price_open", 0.0) or 0.0),
                    "price_current": float(getattr(position, "price_current", 0.0) or 0.0),
                    "stop_loss": float(getattr(position, "sl", 0.0) or 0.0),
                    "take_profit": float(getattr(position, "tp", 0.0) or 0.0),
                    "comment": str(getattr(position, "comment", "") or ""),
                    "magic": int(getattr(position, "magic", 0) or 0),
                    "opened_at": str(pd.to_datetime(int(getattr(position, "time", 0) or 0), unit="s")),
                }
            )
        return managed_positions

    def get_strategy_trade_health(self, symbol: str | None = None, lookback_days: int = 7) -> dict:
        self._connect()
        resolved_symbol = None
        if symbol:
            self._ensure_symbol(symbol)
            resolved_symbol = self.config.data.symbol

        now = pd.Timestamp.utcnow().tz_localize(None)
        date_from = (now - pd.Timedelta(days=max(1, int(lookback_days)))).to_pydatetime()
        date_to = now.to_pydatetime()
        raw_deals = mt5.history_deals_get(date_from, date_to)
        if raw_deals is None:
            raise RuntimeError(f"MetaTrader5 history_deals_get failed: {mt5.last_error()}")

        closing_entries = {
            int(getattr(mt5, "DEAL_ENTRY_OUT", 1)),
            int(getattr(mt5, "DEAL_ENTRY_OUT_BY", 3)),
            int(getattr(mt5, "DEAL_ENTRY_INOUT", 2)),
            int(getattr(mt5, "DEAL_ENTRY_INOUT_BY", 4)),
        }
        managed_deals: list[dict] = []
        for deal in raw_deals:
            if int(getattr(deal, "magic", 0) or 0) != int(self.config.broker.magic):
                continue
            deal_symbol = str(getattr(deal, "symbol", "") or "")
            if resolved_symbol and deal_symbol != resolved_symbol:
                continue
            entry = int(getattr(deal, "entry", -1) or -1)
            if entry not in closing_entries:
                continue
            profit = float(getattr(deal, "profit", 0.0) or 0.0)
            commission = float(getattr(deal, "commission", 0.0) or 0.0)
            swap = float(getattr(deal, "swap", 0.0) or 0.0)
            fee = float(getattr(deal, "fee", 0.0) or 0.0)
            managed_deals.append(
                {
                    "ticket": int(getattr(deal, "ticket", 0) or 0),
                    "order": int(getattr(deal, "order", 0) or 0),
                    "position_id": int(getattr(deal, "position_id", 0) or 0),
                    "symbol": deal_symbol,
                    "entry": entry,
                    "time": pd.to_datetime(int(getattr(deal, "time", 0) or 0), unit="s"),
                    "profit": profit,
                    "commission": commission,
                    "swap": swap,
                    "fee": fee,
                    "pnl": profit + commission + swap + fee,
                }
            )

        summary = summarize_trade_health(managed_deals, now=now)
        summary["symbol"] = resolved_symbol or symbol or self.config.data.symbol
        summary["lookback_days"] = int(lookback_days)
        return summary

    def update_position_protection(
        self,
        symbol: str,
        ticket: int,
        stop_loss: float,
        take_profit: float,
    ) -> dict:
        self._ensure_symbol(symbol)
        symbol = self.config.data.symbol
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": symbol,
            "position": int(ticket),
            "sl": float(stop_loss),
            "tp": float(take_profit),
        }
        result = mt5.order_send(request)
        if result is None:
            raise RuntimeError(f"MetaTrader5 protection update failed: {mt5.last_error()}")
        self._validate_trade_result(result, "protection update")
        return {
            "request": request,
            "result": result._asdict(),
        }

    def close_position_partial(
        self,
        symbol: str,
        ticket: int,
        volume: float,
        position_action: str,
        market: MarketSnapshot | None = None,
    ) -> dict:
        symbol_info = self._ensure_symbol(symbol)
        symbol = self.config.data.symbol
        market = market or self.get_market_snapshot(symbol)
        close_is_buy = position_action == "SELL"
        base_request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "position": int(ticket),
            "volume": float(volume),
            "type": mt5.ORDER_TYPE_BUY if close_is_buy else mt5.ORDER_TYPE_SELL,
            "price": market.ask if close_is_buy else market.bid,
            "deviation": self.config.broker.deviation,
            "magic": self.config.broker.magic,
            "comment": f"{self.config.broker.comment}-partial-close",
            "type_time": mt5.ORDER_TIME_GTC,
        }

        filling_candidates = []
        preferred_filling = getattr(symbol_info, "filling_mode", None)
        for filling in [
            preferred_filling,
            getattr(mt5, "ORDER_FILLING_RETURN", None),
            getattr(mt5, "ORDER_FILLING_IOC", None),
            getattr(mt5, "ORDER_FILLING_FOK", None),
        ]:
            if filling is None or filling in filling_candidates:
                continue
            filling_candidates.append(filling)

        last_failure = None
        check_payload = None
        result_payload = None
        request = None
        for filling in filling_candidates:
            request = dict(base_request)
            request["type_filling"] = int(filling)
            check = mt5.order_check(request)
            if check is None:
                last_failure = RuntimeError(f"MetaTrader5 order_check failed: {mt5.last_error()}")
                continue
            try:
                self._validate_order_check(check)
            except RuntimeError as exc:
                last_failure = exc
                continue

            result = mt5.order_send(request)
            if result is None:
                last_failure = RuntimeError(f"MetaTrader5 partial close failed: {mt5.last_error()}")
                continue
            try:
                self._validate_trade_result(result, "partial close")
            except RuntimeError as exc:
                last_failure = exc
                continue
            check_payload = check._asdict()
            result_payload = result._asdict()
            break

        if request is None or check_payload is None or result_payload is None:
            raise last_failure or RuntimeError("MetaTrader5 partial close failed for all supported filling types")

        return {
            "request": request,
            "check": check_payload,
            "result": result_payload,
            "market": asdict(market),
        }

    def place_order(self, symbol: str, plan: TradePlan, market: MarketSnapshot | None = None) -> dict:
        symbol_info = self._ensure_symbol(symbol)
        symbol = self.config.data.symbol
        market = market or self.get_market_snapshot(symbol)
        is_buy = plan.action == "BUY"
        base_request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": float(plan.quantity),
            "type": mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL,
            "price": market.ask if is_buy else market.bid,
            "sl": float(plan.stop_loss),
            "tp": float(plan.take_profit),
            "deviation": self.config.broker.deviation,
            "magic": self.config.broker.magic,
            "comment": self.config.broker.comment,
            "type_time": mt5.ORDER_TIME_GTC,
        }
        filling_candidates = []
        preferred_filling = getattr(symbol_info, "filling_mode", None)
        for filling in [
            preferred_filling,
            getattr(mt5, "ORDER_FILLING_RETURN", None),
            getattr(mt5, "ORDER_FILLING_IOC", None),
            getattr(mt5, "ORDER_FILLING_FOK", None),
        ]:
            if filling is None or filling in filling_candidates:
                continue
            filling_candidates.append(filling)

        last_failure = None
        check_payload = None
        result_payload = None
        request = None
        for filling in filling_candidates:
            request = dict(base_request)
            request["type_filling"] = int(filling)
            check = mt5.order_check(request)
            if check is None:
                last_failure = RuntimeError(f"MetaTrader5 order_check failed: {mt5.last_error()}")
                continue
            try:
                self._validate_order_check(check)
            except RuntimeError as exc:
                last_failure = exc
                continue

            result = mt5.order_send(request)
            if result is None:
                last_failure = RuntimeError(f"MetaTrader5 order_send failed: {mt5.last_error()}")
                continue
            try:
                self._validate_trade_result(result, "order send")
            except RuntimeError as exc:
                last_failure = exc
                continue
            check_payload = check._asdict()
            result_payload = result._asdict()
            break

        if request is None or check_payload is None or result_payload is None:
            raise last_failure or RuntimeError("MetaTrader5 order_send failed for all supported filling types")

        self._enforce_fill_slippage_guard(
            symbol=symbol,
            symbol_info=symbol_info,
            side=plan.action,
            request=request,
            result_payload=result_payload,
        )

        return {
            "request": request,
            "check": check_payload,
            "result": result_payload,
            "plan": asdict(plan),
            "market": asdict(market),
            "symbol_info": {
                "digits": int(getattr(symbol_info, "digits", 0) or 0),
                "point": float(getattr(symbol_info, "point", 0.0) or 0.0),
                "trade_stops_level": int(getattr(symbol_info, "trade_stops_level", 0) or 0),
            },
        }

    def shutdown(self) -> None:
        if self._connected and mt5 is not None:
            mt5.shutdown()
            self._connected = False
