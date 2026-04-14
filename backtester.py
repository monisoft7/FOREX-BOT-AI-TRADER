from __future__ import annotations

from decimal import Decimal, InvalidOperation

import pandas as pd

from config import BotConfig
from risk_manager import AdaptiveRiskManager, estimate_pip_value, infer_pip_size
from session_filter import TradingSessionFilter
from strategy import generate_signal


def infer_quote_point(config: BotConfig, row: pd.Series) -> float:
    if config.data.point:
        return config.data.point

    pip_size = infer_pip_size(
        config.data.symbol,
        point=config.data.point,
        digits=config.data.digits,
    )
    close_value = row.get("close", 0)
    try:
        decimals = max(0, -Decimal(str(close_value)).as_tuple().exponent)
    except (InvalidOperation, TypeError):
        decimals = 0

    pip_decimals = max(0, -Decimal(str(pip_size)).as_tuple().exponent)
    if decimals > pip_decimals:
        return pip_size / 10.0
    return pip_size


def extract_spread_pips(row: pd.Series, config: BotConfig) -> float:
    if "spread_pips" in row and pd.notna(row["spread_pips"]):
        return max(float(row["spread_pips"]), 0.0)

    if "spread" in row and pd.notna(row["spread"]):
        raw_spread = float(row["spread"])
        if raw_spread > 0:
            pip_size = infer_pip_size(
                config.data.symbol,
                point=config.data.point,
                digits=config.data.digits,
            )
            point_size = infer_quote_point(config, row)
            return max(raw_spread * point_size / pip_size, 0.0)

    return config.backtest.default_spread_pips


def pips_to_price(config: BotConfig, pips: float) -> float:
    return pips * infer_pip_size(
        config.data.symbol,
        point=config.data.point,
        digits=config.data.digits,
    )


def compute_trailing_stop(
    config: BotConfig,
    position: dict,
    row: pd.Series,
    spread_pips: float,
) -> float | None:
    atr = float(row["atr"])
    action = position["action"]
    entry = float(position["entry"])
    current_close = float(row["close"])
    current_spread_price = pips_to_price(config, spread_pips)
    initial_stop = float(position.get("initial_stop_loss", position.get("stop_loss", entry)))
    initial_r = float(position.get("initial_r", abs(entry - initial_stop)))
    if initial_r <= 0:
        return None

    current_stop = float(position["stop_loss"])
    if action == "BUY":
        current_exit_side_price = current_close - current_spread_price * 0.5
        progress = current_exit_side_price - entry
        candidate = current_stop
        if progress >= initial_r * config.risk.break_even_r_multiple:
            candidate = max(candidate, entry)
        trailing_stop = current_exit_side_price - atr * config.risk.trailing_atr_multiplier
        candidate = max(candidate, trailing_stop)
        return candidate if candidate > current_stop else None

    current_exit_side_price = current_close + current_spread_price * 0.5
    progress = entry - current_exit_side_price
    candidate = current_stop
    if progress >= initial_r * config.risk.break_even_r_multiple:
        candidate = min(candidate, entry)
    trailing_stop = current_exit_side_price + atr * config.risk.trailing_atr_multiplier
    candidate = min(candidate, trailing_stop)
    return candidate if candidate < current_stop else None


class Backtester:
    def __init__(self, data: pd.DataFrame, model_bundle, config: BotConfig, news_filter):
        self.data = data.copy().reset_index(drop=True)
        self.model_bundle = model_bundle
        self.config = config
        self.news_filter = news_filter
        self.risk_manager = AdaptiveRiskManager(config)
        self.session_filter = TradingSessionFilter(config)

        self.last_trade_time = None
        self.last_trade_result = None

        self.balance = config.runtime.initial_balance
        self.peak_balance = self.balance
        self.equity_curve: list[float] = []
        self.trades: list[dict] = []
        self.position: dict | None = None
        self.daily_start_balance: dict[pd.Timestamp, float] = {}

    def run(self) -> dict:
        warmup = 1
        for i in range(warmup, len(self.data)):
            row = self.data.iloc[i]
            timestamp = pd.Timestamp(row["datetime"])
            had_position_at_bar_open = self.position is not None
            if had_position_at_bar_open:
                self._manage_open_position(row, timestamp)
            else:
                if self._session_allowed(timestamp) and not self._daily_loss_limit_hit(timestamp):
                    history = self.data.iloc[:i]
                    if not history.empty:
                        signal_row = history.iloc[-1]
                        news_impact = self.news_filter.evaluate(timestamp, self.config.data.symbol)
                        decision = generate_signal(history, self.model_bundle, self.config, news_impact)
                        trade_eligibility = self.risk_manager.assess_trade_eligibility(
                            decision=decision,
                            row=signal_row,
                            equity=self.balance,
                            peak_equity=self.peak_balance,
                            symbol=self.config.data.symbol,
                            spread_pips=self._extract_spread_pips(row),
                            news_impact=news_impact,
                            entry_price=float(row["open"]),
                        )
                        plan = trade_eligibility.plan
                        if self.last_trade_time is not None:
                            candles_passed = (timestamp - self.last_trade_time).seconds / 300

                            if self.last_trade_result == "LOSS" and candles_passed < 3:
                                plan = None

                        if plan:
                            self._open_position(plan, row, timestamp)
                            self._manage_open_position(row, timestamp)

            self.equity_curve.append(self.balance)
            self.peak_balance = max(self.peak_balance, self.balance)

        if self.position is not None:
            last_row = self.data.iloc[-1]
            self._close_position(
                exit_price=float(last_row["close"]),
                timestamp=pd.Timestamp(last_row["datetime"]),
                exit_reason="end_of_backtest",
                exit_kind="market",
                spread_pips=self._extract_spread_pips(last_row),
            )

        return self._results()

    def _session_allowed(self, timestamp: pd.Timestamp) -> bool:
        return self.session_filter.evaluate(timestamp).allowed

    def _daily_loss_limit_hit(self, timestamp: pd.Timestamp) -> bool:
        day_key = timestamp.normalize()
        self.daily_start_balance.setdefault(day_key, self.balance)
        starting_balance = self.daily_start_balance[day_key]
        if starting_balance <= 0:
            return False
        daily_drawdown = (starting_balance - self.balance) / starting_balance
        return daily_drawdown >= self.config.risk.max_daily_drawdown

    def _extract_spread_pips(self, row: pd.Series) -> float:
        return extract_spread_pips(row, self.config)

    def _infer_quote_point(self, row: pd.Series) -> float:
        return infer_quote_point(self.config, row)

    def _pips_to_price(self, pips: float) -> float:
        return pips_to_price(self.config, pips)

    def _apply_entry_costs(self, action: str, reference_price: float, spread_pips: float) -> float:
        half_spread = self._pips_to_price(spread_pips) * 0.5
        slippage = self._pips_to_price(self.config.backtest.slippage_pips)
        if action == "BUY":
            return reference_price + half_spread + slippage
        return reference_price - half_spread - slippage

    def _apply_market_exit_costs(self, action: str, reference_price: float, spread_pips: float) -> float:
        half_spread = self._pips_to_price(spread_pips) * 0.5
        slippage = self._pips_to_price(self.config.backtest.slippage_pips)
        if action == "BUY":
            return reference_price - half_spread - slippage
        return reference_price + half_spread + slippage

    def _apply_level_exit_slippage(self, action: str, level_price: float) -> float:
        slippage = self._pips_to_price(self.config.backtest.slippage_pips)
        if action == "BUY":
            return level_price - slippage
        return level_price + slippage

    def _open_position(self, plan, row: pd.Series, timestamp: pd.Timestamp) -> None:
        spread_pips = self._extract_spread_pips(row)
        planned_entry = float(plan.entry)
        entry = self._apply_entry_costs(plan.action, planned_entry, spread_pips)
        price_shift = entry - planned_entry
        stop_loss = float(plan.stop_loss) + price_shift
        take_profit = float(plan.take_profit) + price_shift
        take_profit_levels = self._build_take_profit_levels(plan, entry, price_shift=price_shift)
        self.position = {
            "action": plan.action,
            "entry": entry,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "quantity": plan.quantity,
            "initial_quantity": plan.quantity,
            "confidence": plan.confidence,
            "opened_at": timestamp,
            "reasons": list(plan.reasons),
            "metadata": dict(plan.metadata),
            "take_profit_levels": take_profit_levels,
            "realized_gross_pnl": 0.0,
            "realized_commission": 0.0,
            "partial_exits": [],
            "initial_stop_loss": stop_loss,
            "initial_r": abs(entry - stop_loss),
            "entry_spread_pips": spread_pips,
        }

    def _manage_open_position(self, row: pd.Series, timestamp: pd.Timestamp) -> None:
        if self.position is None:
            return

        low = float(row["low"])
        high = float(row["high"])
        stop = float(self.position["stop_loss"])
        spread_price = self._pips_to_price(self._extract_spread_pips(row))
        pending_targets = self._pending_take_profit_levels()

        if self.position["action"] == "BUY":
            exit_side_low = low - spread_price * 0.5
            exit_side_high = high - spread_price * 0.5
            hit_stop = exit_side_low <= stop
            hit_target = any(exit_side_high >= float(level["price"]) for level in pending_targets)
        else:
            exit_side_low = low + spread_price * 0.5
            exit_side_high = high + spread_price * 0.5
            hit_stop = exit_side_high >= stop
            hit_target = any(exit_side_low <= float(level["price"]) for level in pending_targets)

        if hit_stop and hit_target:
            if self.config.backtest.intrabar_exit_assumption == "optimistic":
                self._process_take_profit_hits(row, timestamp)
            else:
                self._close_position(stop, timestamp, "stop_loss", "level", self._extract_spread_pips(row))
            return

        if hit_stop:
            self._close_position(stop, timestamp, "stop_loss", "level", self._extract_spread_pips(row))
            return

        if hit_target:
            self._process_take_profit_hits(row, timestamp)
            return

        self._update_trailing_stop(row)

    def _build_take_profit_levels(self, plan, entry: float, price_shift: float = 0.0) -> list[dict]:
        configured_levels = list(plan.take_profit_levels or [])
        if not configured_levels:
            configured_levels = [{"name": "tp_final", "price": float(plan.take_profit) + price_shift, "fraction": 1.0}]

        levels: list[dict] = []
        remaining_quantity = float(plan.quantity)
        for index, level in enumerate(configured_levels):
            is_last = index == len(configured_levels) - 1
            fraction = float(level.get("fraction", 0.0) or 0.0)
            quantity = remaining_quantity if is_last else max(0.0, float(plan.quantity) * fraction)
            quantity = min(quantity, remaining_quantity)
            remaining_quantity = max(0.0, remaining_quantity - quantity)
            levels.append(
                {
                    "name": str(level.get("name", f"tp{index + 1}") or f"tp{index + 1}"),
                    "price": float(level.get("price", plan.take_profit) or plan.take_profit) + price_shift,
                    "fraction": fraction if not is_last else round(quantity / max(float(plan.quantity), 1e-9), 6),
                    "quantity": quantity,
                    "filled": False,
                }
            )
        return levels

    def _pending_take_profit_levels(self) -> list[dict]:
        if self.position is None:
            return []
        return [level for level in self.position.get("take_profit_levels", []) if not level.get("filled")]

    def _take_profit_level_hit(self, level: dict, row: pd.Series) -> bool:
        spread_price = self._pips_to_price(self._extract_spread_pips(row))
        high = float(row["high"])
        low = float(row["low"])
        price = float(level["price"])
        if self.position["action"] == "BUY":
            exit_side_high = high - spread_price * 0.5
            return exit_side_high >= price
        exit_side_low = low + spread_price * 0.5
        return exit_side_low <= price

    def _process_take_profit_hits(self, row: pd.Series, timestamp: pd.Timestamp) -> None:
        if self.position is None:
            return
        for level in self._pending_take_profit_levels():
            if not self._take_profit_level_hit(level, row):
                break
            self._execute_partial_exit(
                exit_price=float(level["price"]),
                timestamp=timestamp,
                exit_reason=str(level["name"]),
                exit_kind="level",
                spread_pips=self._extract_spread_pips(row),
                quantity=float(level["quantity"]),
                mark_level=level,
            )
            if self.position is None:
                break

    def _update_trailing_stop(self, row: pd.Series) -> None:
        if self.position is None:
            return

        new_stop = compute_trailing_stop(
            self.config,
            self.position,
            row,
            spread_pips=self._extract_spread_pips(row),
        )
        if new_stop is not None:
            self.position["stop_loss"] = new_stop

    def _execute_partial_exit(
        self,
        exit_price: float,
        timestamp: pd.Timestamp,
        exit_reason: str,
        exit_kind: str,
        spread_pips: float,
        quantity: float,
        mark_level: dict | None = None,
    ) -> None:
        if self.position is None:
            return

        close_quantity = min(float(quantity), float(self.position["quantity"]))
        if close_quantity <= 0:
            return

        if exit_kind == "market":
            filled_exit = self._apply_market_exit_costs(self.position["action"], exit_price, spread_pips)
        else:
            filled_exit = self._apply_level_exit_slippage(self.position["action"], exit_price)

        gross_pnl = self._calculate_pnl(
            action=self.position["action"],
            entry=float(self.position["entry"]),
            exit_price=filled_exit,
            quantity=close_quantity,
        )
        commission = self.config.backtest.round_trip_commission_per_lot * close_quantity
        pnl = gross_pnl - commission
        self.balance += pnl
        self.position["realized_gross_pnl"] = float(self.position.get("realized_gross_pnl", 0.0) or 0.0) + gross_pnl
        self.position["realized_commission"] = float(self.position.get("realized_commission", 0.0) or 0.0) + commission
        self.position.setdefault("partial_exits", []).append(
            {
                "reason": exit_reason,
                "quantity": close_quantity,
                "exit": filled_exit,
                "gross_pnl": gross_pnl,
                "commission": commission,
                "pnl": pnl,
                "closed_at": timestamp,
            }
        )
        self.position["quantity"] = max(0.0, float(self.position["quantity"]) - close_quantity)
        if mark_level is not None:
            mark_level["filled"] = True
            mark_level["filled_at"] = timestamp
            mark_level["filled_exit"] = filled_exit

        if self.position["quantity"] > 0 and exit_reason.startswith("tp"):
            entry = float(self.position["entry"])
            if self.position["action"] == "BUY":
                self.position["stop_loss"] = max(float(self.position["stop_loss"]), entry)
            else:
                self.position["stop_loss"] = min(float(self.position["stop_loss"]), entry)

        if self.position["quantity"] <= 1e-12:
            self._finalize_position(timestamp, filled_exit, exit_reason)

    def _close_position(
        self,
        exit_price: float,
        timestamp: pd.Timestamp,
        exit_reason: str,
        exit_kind: str,
        spread_pips: float,
    ) -> None:
        if self.position is None:
            return
        remaining_quantity = float(self.position["quantity"])
        self._execute_partial_exit(
            exit_price=exit_price,
            timestamp=timestamp,
            exit_reason=exit_reason,
            exit_kind=exit_kind,
            spread_pips=spread_pips,
            quantity=remaining_quantity,
        )

    def _finalize_position(self, timestamp: pd.Timestamp, filled_exit: float, exit_reason: str) -> None:
        if self.position is None:
            return

        total_gross_pnl = float(self.position.get("realized_gross_pnl", 0.0) or 0.0)
        total_commission = float(self.position.get("realized_commission", 0.0) or 0.0)
        total_pnl = total_gross_pnl - total_commission
        metadata = dict(self.position["metadata"])
        metadata["partial_exits"] = list(self.position.get("partial_exits", []))
        metadata["initial_quantity"] = float(self.position.get("initial_quantity", 0.0) or 0.0)

        self.trades.append(
            {
                "symbol": self.config.data.symbol,
                "action": self.position["action"],
                "opened_at": self.position["opened_at"],
                "closed_at": timestamp,
                "entry": self.position["entry"],
                "exit": filled_exit,
                "gross_pnl": total_gross_pnl,
                "commission": total_commission,
                "pnl": total_pnl,
                "confidence": self.position["confidence"],
                "exit_reason": exit_reason,
                "reasons": self.position["reasons"],
                "metadata": metadata,
            }
        )
        self.position = None

        self.last_trade_time = timestamp
        self.last_trade_result = "LOSS" if total_pnl < 0 else "WIN"
        
    def _calculate_pnl(self, action: str, entry: float, exit_price: float, quantity: float) -> float:
        pip_size = infer_pip_size(
            self.config.data.symbol,
            point=self.config.data.point,
            digits=self.config.data.digits,
        )
        pip_value = estimate_pip_value(
            self.config.data.symbol,
            entry,
            point=self.config.data.point,
            digits=self.config.data.digits,
            tick_size=self.config.data.tick_size,
            tick_value=self.config.data.tick_value,
            contract_size=self.config.data.contract_size,
        )
        price_diff = exit_price - entry if action == "BUY" else entry - exit_price
        return (price_diff / pip_size) * pip_value * quantity

    def _results(self) -> dict:
        trades = pd.DataFrame(self.trades)
        if trades.empty:
            return {
                "error": "No trades executed",
                "final_balance": round(self.balance, 2),
            }

        wins = trades[trades["pnl"] > 0]
        losses = trades[trades["pnl"] <= 0]
        gross_profit = float(wins["pnl"].sum())
        gross_loss = abs(float(losses["pnl"].sum()))

        equity = pd.Series(self.equity_curve or [self.balance])
        peak = equity.cummax()
        drawdown = ((equity - peak) / peak).min()

        return {
            "symbol": self.config.data.symbol,
            "trades": int(len(trades)),
            "final_balance": round(self.balance, 2),
            "net_profit": round(float(trades["pnl"].sum()), 2),
            "gross_profit": round(gross_profit, 2),
            "gross_loss": round(gross_loss, 2),
            "win_rate": round(float((trades["pnl"] > 0).mean()), 4),
            "profit_factor": round(gross_profit / gross_loss, 4) if gross_loss else None,
            "max_drawdown": round(float(drawdown), 4),
            "sample_trades": trades.head(5).to_dict(orient="records"),
        }
