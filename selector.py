from __future__ import annotations

from typing import Any

from backtester import Backtester
from config import BotConfig
from ml_model import train_direction_model
from news_filter import build_news_filter
from progress import emit_trace


def build_walk_forward_windows(dataset_rows: int, config: BotConfig) -> list[tuple[int, int]]:
    initial_train = max(
        config.model.min_train_size,
        int(dataset_rows * config.selector.initial_train_fraction),
    )
    if dataset_rows - initial_train < config.selector.min_test_rows:
        return []

    remaining = dataset_rows - initial_train
    window_size = max(config.selector.min_test_rows, remaining // config.selector.walk_forward_splits)

    windows: list[tuple[int, int]] = []
    train_end = initial_train
    for index in range(config.selector.walk_forward_splits):
        if dataset_rows - train_end < config.selector.min_test_rows:
            break
        test_end = min(dataset_rows, train_end + window_size)
        if index == config.selector.walk_forward_splits - 1:
            test_end = dataset_rows
        windows.append((train_end, test_end))
        train_end = test_end
    return windows


def normalized_profit_factor(metrics: dict[str, Any], config: BotConfig) -> float:
    profit_factor = metrics.get("profit_factor")
    if profit_factor is not None:
        return float(profit_factor)

    gross_profit = float(metrics.get("gross_profit", 0.0) or 0.0)
    gross_loss = float(metrics.get("gross_loss", 0.0) or 0.0)
    if gross_profit > 0.0 and gross_loss == 0.0:
        return float(max(config.selector.min_profit_factor, 1.0))
    return 0.0


def window_passes(metrics: dict[str, Any], config: BotConfig) -> bool:
    return (
        metrics.get("trades", 0) >= config.selector.min_window_trades
        and metrics.get("net_profit", float("-inf")) >= config.selector.min_net_profit
        and normalized_profit_factor(metrics, config) >= config.selector.min_profit_factor
        and metrics.get("model_accuracy", 0.0) >= config.selector.min_model_accuracy
        and abs(metrics.get("max_drawdown", 0.0)) <= config.selector.max_drawdown
    )


def _summary_drawdown_limit(config: BotConfig) -> float:
    return float(config.selector.max_drawdown) * 1.10


def _summary_profit_factor_limit(
    *,
    passing_windows: int,
    total_net_profit: float,
    average_model_accuracy: float,
    config: BotConfig,
) -> float:
    base_limit = float(config.selector.min_profit_factor)
    if (
        passing_windows >= config.selector.min_passing_windows
        and total_net_profit >= config.selector.min_net_profit
        and average_model_accuracy >= config.selector.min_model_accuracy
    ):
        return max(
            float(config.selector.summary_profit_factor_floor),
            base_limit - float(config.selector.summary_profit_factor_tolerance),
        )
    return base_limit


def _summary_failure_reasons(
    *,
    passing_windows: int,
    total_trades: int,
    total_net_profit: float,
    average_profit_factor: float,
    average_model_accuracy: float,
    worst_drawdown: float,
    config: BotConfig,
) -> list[str]:
    reasons: list[str] = []
    summary_profit_factor_limit = _summary_profit_factor_limit(
        passing_windows=passing_windows,
        total_net_profit=total_net_profit,
        average_model_accuracy=average_model_accuracy,
        config=config,
    )

    if passing_windows < config.selector.min_passing_windows:
        reasons.append(
            f"passing windows {passing_windows}/{config.selector.min_passing_windows} is below minimum"
        )
    if total_trades < config.selector.min_total_trades:
        reasons.append(
            f"total trades {total_trades} is below minimum {config.selector.min_total_trades}"
        )
    if total_net_profit < config.selector.min_net_profit:
        reasons.append(
            f"total net profit {total_net_profit:.2f} is below minimum {config.selector.min_net_profit:.2f}"
        )
    if average_profit_factor < summary_profit_factor_limit:
        reasons.append(
            f"average profit factor {average_profit_factor:.2f} is below minimum {summary_profit_factor_limit:.2f}"
        )
    if average_model_accuracy < config.selector.min_model_accuracy:
        reasons.append(
            f"average model accuracy {average_model_accuracy:.3f} is below minimum {config.selector.min_model_accuracy:.3f}"
        )

    summary_drawdown_limit = _summary_drawdown_limit(config)
    if abs(worst_drawdown) > summary_drawdown_limit:
        reasons.append(
            f"worst drawdown {abs(worst_drawdown):.2%} exceeds summary tolerance {summary_drawdown_limit:.2%}"
        )

    return reasons


def summarize_walk_forward(windows: list[dict[str, Any]], config: BotConfig) -> dict[str, Any]:
    if not windows:
        return {
            "qualified": False,
            "reason": "not enough rows for walk-forward evaluation",
            "windows_total": 0,
            "passing_windows": 0,
            "total_trades": 0,
            "total_net_profit": 0.0,
            "average_profit_factor": None,
            "average_model_accuracy": None,
            "worst_drawdown": None,
        }

    passing_windows = sum(1 for item in windows if item["passes"])
    total_trades = sum(item.get("trades", 0) for item in windows)
    total_net_profit = sum(item.get("net_profit", 0.0) for item in windows)
    average_profit_factor = sum(normalized_profit_factor(item, config) for item in windows) / len(windows)
    average_model_accuracy = sum(item.get("model_accuracy", 0.0) for item in windows) / len(windows)
    worst_drawdown = min(item.get("max_drawdown", 0.0) for item in windows)
    summary_profit_factor_limit = _summary_profit_factor_limit(
        passing_windows=passing_windows,
        total_net_profit=total_net_profit,
        average_model_accuracy=average_model_accuracy,
        config=config,
    )

    failure_reasons = _summary_failure_reasons(
        passing_windows=passing_windows,
        total_trades=total_trades,
        total_net_profit=total_net_profit,
        average_profit_factor=average_profit_factor,
        average_model_accuracy=average_model_accuracy,
        worst_drawdown=worst_drawdown,
        config=config,
    )
    qualified = not failure_reasons

    return {
        "qualified": qualified,
        "reason": "symbol passed walk-forward selector" if qualified else "; ".join(failure_reasons),
        "windows_total": len(windows),
        "passing_windows": passing_windows,
        "total_trades": total_trades,
        "total_net_profit": round(total_net_profit, 2),
        "average_profit_factor": round(average_profit_factor, 4),
        "average_model_accuracy": round(average_model_accuracy, 4),
        "worst_drawdown": round(worst_drawdown, 4),
        "summary_drawdown_limit": round(_summary_drawdown_limit(config), 4),
        "summary_profit_factor_limit": round(summary_profit_factor_limit, 4),
    }


def run_walk_forward_analysis(dataset, config: BotConfig) -> dict[str, Any]:
    windows = build_walk_forward_windows(len(dataset), config)
    evaluated_windows: list[dict[str, Any]] = []
    news_filter = build_news_filter(config, purpose="selector")
    emit_trace(config, f"walk-forward start symbol={config.data.symbol} windows={len(windows)}")

    for index, (train_end, test_end) in enumerate(windows, start=1):
        train_df = dataset.iloc[:train_end].copy()
        test_df = dataset.iloc[train_end:test_end].copy()
        emit_trace(
            config,
            f"walk-forward window={index}/{len(windows)} symbol={config.data.symbol} train_rows={len(train_df)} test_rows={len(test_df)}",
        )
        emit_trace(config, f"walk-forward train start symbol={config.data.symbol} window={index}")
        model_bundle = train_direction_model(train_df, config)
        emit_trace(
            config,
            f"walk-forward train done symbol={config.data.symbol} window={index} accuracy={model_bundle.accuracy:.4f}",
        )
        emit_trace(config, f"walk-forward backtest start symbol={config.data.symbol} window={index}")
        result = Backtester(test_df, model_bundle, config, news_filter).run()
        metrics = {
            "window": index,
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "trades": result.get("trades", 0),
            "net_profit": result.get("net_profit", 0.0),
            "profit_factor": result.get("profit_factor"),
            "gross_profit": result.get("gross_profit", 0.0),
            "gross_loss": result.get("gross_loss", 0.0),
            "max_drawdown": result.get("max_drawdown", 0.0),
            "model_accuracy": round(model_bundle.accuracy, 4),
            "model_training_rows": model_bundle.training_rows,
        }
        metrics["passes"] = window_passes(metrics, config)
        evaluated_windows.append(metrics)
        emit_trace(
            config,
            f"walk-forward window done symbol={config.data.symbol} window={index} trades={metrics['trades']} net_profit={metrics['net_profit']}",
        )

    emit_trace(config, f"walk-forward done symbol={config.data.symbol}")
    return {
        "summary": summarize_walk_forward(evaluated_windows, config),
        "windows": evaluated_windows,
    }
