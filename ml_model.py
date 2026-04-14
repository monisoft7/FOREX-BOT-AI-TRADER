from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, UTC
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from config import BotConfig, timeframe_label_prefix
from risk_manager import estimate_pip_value, infer_pip_size


@dataclass
class NullDirectionModel:
    feature_columns: list[str]
    accuracy: float = 0.5

    def predict_proba(self, values):
        rows = len(values)
        return [[0.5, 0.5] for _ in range(rows)]


@dataclass
class DirectionModelBundle:
    model: object
    feature_columns: list[str]
    accuracy: float
    training_rows: int = 0
    profile: dict[str, Any] = field(default_factory=dict)
    qualification: dict[str, Any] | None = None
    version: str | None = None
    artifact_path: str | None = None
    registry_path: str | None = None

    def predict_proba(self, df: pd.DataFrame):
        return self.model.predict_proba(df[self.feature_columns])


def build_feature_columns(config: BotConfig) -> list[str]:
    features = list(config.model.feature_columns)
    for timeframe in config.data.trend_timeframes:
        prefix = timeframe_label_prefix(timeframe)
        features.extend(
            [
                f"{prefix}_close",
                f"{prefix}_ema20",
                f"{prefix}_ema50",
                f"{prefix}_ema200",
                f"{prefix}_ema20_slope",
                f"{prefix}_ema50_slope",
                f"{prefix}_rsi",
                f"{prefix}_adx",
                f"{prefix}_atr",
                f"{prefix}_atr_pct",
                f"{prefix}_trend_bias",
                f"{prefix}_momentum_bias",
                f"{prefix}_doji",
                f"{prefix}_hammer",
                f"{prefix}_shooting_star",
                f"{prefix}_engulfing_bull",
                f"{prefix}_engulfing_bear",
            ]
        )
    return features


def _commission_pips(close_price: float, config: BotConfig) -> float:
    pip_value = estimate_pip_value(
        config.data.symbol,
        close_price,
        point=config.data.point,
        digits=config.data.digits,
        tick_size=config.data.tick_size,
        tick_value=config.data.tick_value,
        contract_size=config.data.contract_size,
    )
    if pip_value <= 0:
        return 0.0
    return config.backtest.round_trip_commission_per_lot / pip_value


def annotate_directional_targets(df: pd.DataFrame, config: BotConfig) -> pd.DataFrame:
    frame = df.copy()
    pip_size = infer_pip_size(
        config.data.symbol,
        point=config.data.point,
        digits=config.data.digits,
    )

    frame["future_close"] = frame["close"].shift(-config.model.horizon_bars)
    frame["future_move_pips"] = (frame["future_close"] - frame["close"]) / pip_size
    frame["atr_pips"] = frame["atr"] / pip_size
    frame["commission_pips"] = frame["close"].apply(lambda price: _commission_pips(float(price), config))

    cost_hurdle = (
        config.backtest.default_spread_pips
        + config.backtest.slippage_pips * 2.0
        + frame["commission_pips"]
    ) * config.model.cost_hurdle_multiplier
    atr_hurdle = frame["atr_pips"] * config.model.neutral_zone_atr_multiplier
    frame["required_move_pips"] = np.maximum(
        config.model.min_target_move_pips,
        np.maximum(cost_hurdle, atr_hurdle),
    )

    frame["target"] = np.nan
    frame.loc[frame["future_move_pips"] > frame["required_move_pips"], "target"] = 1
    frame.loc[frame["future_move_pips"] < -frame["required_move_pips"], "target"] = 0

    move_strength = frame["future_move_pips"].abs() / frame["required_move_pips"].replace(0, np.nan)
    frame["sample_weight"] = move_strength.clip(lower=1.0, upper=4.0).fillna(1.0)
    return frame


def prepare_training_frame(
    df: pd.DataFrame,
    config: BotConfig,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    frame = annotate_directional_targets(df, config)
    feature_columns = [col for col in build_feature_columns(config) if col in frame.columns]
    train = frame.dropna(subset=feature_columns + ["target"]).copy()
    return train[feature_columns], train["target"].astype(int), train["sample_weight"]


def _symbol_slug(symbol: str) -> str:
    normalized = "".join(ch.lower() if ch.isalnum() else "_" for ch in symbol.strip())
    normalized = normalized.strip("_")
    return normalized or "symbol"


def _resolve_registry_path(path_text: str, symbol: str) -> Path:
    slug = _symbol_slug(symbol)
    if "{symbol}" in path_text:
        return Path(path_text.replace("{symbol}", slug))
    path = Path(path_text)
    stem = path.stem
    suffix = path.suffix
    if stem.endswith(f".{slug}"):
        return path
    scoped_name = f"{stem}.{slug}{suffix}" if suffix else f"{path.name}.{slug}"
    return path.with_name(scoped_name)


def _resolve_artifact_root(path_text: str, symbol: str) -> Path:
    slug = _symbol_slug(symbol)
    if "{symbol}" in path_text:
        return Path(path_text.replace("{symbol}", slug))
    path = Path(path_text)
    if path.name.lower() == slug:
        return path
    return path / slug


def _build_model_version() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")


def _round_optional(value: float | int | None, digits: int = 8) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits)


def build_model_profile(
    features: pd.DataFrame,
    config: BotConfig,
    accuracy: float,
    training_rows: int,
) -> dict[str, Any]:
    feature_stats: dict[str, dict[str, float | None]] = {}
    for column in features.columns:
        series = pd.to_numeric(features[column], errors="coerce").dropna()
        if series.empty:
            continue
        feature_stats[column] = {
            "mean": _round_optional(series.mean()),
            "std": _round_optional(series.std(ddof=0)),
            "min": _round_optional(series.min()),
            "max": _round_optional(series.max()),
        }

    return {
        "available": True,
        "symbol": config.data.symbol,
        "execution_timeframe": config.data.execution_timeframe,
        "trend_timeframes": list(config.data.trend_timeframes),
        "trained_at": datetime.now(UTC).isoformat(),
        "feature_columns": list(features.columns),
        "training_rows": int(training_rows),
        "accuracy": round(float(accuracy), 4),
        "feature_stats": feature_stats,
    }


def save_model_profile(profile: dict[str, Any], path_text: str, symbol: str) -> str:
    path = _resolve_registry_path(path_text, symbol)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(path.resolve())


def save_versioned_model_bundle(
    bundle: DirectionModelBundle,
    config: BotConfig,
    symbol: str,
    version: str | None = None,
) -> dict[str, Any]:
    resolved_symbol = str(symbol).upper()
    model_root = _resolve_artifact_root(config.model.artifact_root, resolved_symbol)
    model_root.mkdir(parents=True, exist_ok=True)

    resolved_version = version or _build_model_version()
    version_dir = model_root / resolved_version
    version_dir.mkdir(parents=True, exist_ok=True)

    profile = dict(bundle.profile or {})
    profile_path = version_dir / "profile.json"
    profile_path.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")

    latest_registry_path = save_model_profile(profile, config.model.registry_path, resolved_symbol)

    model_type = "null"
    model_path: Path | None = None
    if not isinstance(bundle.model, NullDirectionModel):
        model_type = "xgboost"
        model_path = version_dir / "model.json"
        bundle.model.save_model(str(model_path))

    manifest = {
        "symbol": resolved_symbol,
        "version": resolved_version,
        "created_at": datetime.now(UTC).isoformat(),
        "model_type": model_type,
        "feature_columns": list(bundle.feature_columns),
        "accuracy": round(float(bundle.accuracy), 4),
        "training_rows": int(bundle.training_rows),
        "profile": profile,
        "qualification": bundle.qualification,
        "profile_path": str(profile_path.resolve()),
        "latest_registry_path": latest_registry_path,
        "model_path": str(model_path.resolve()) if model_path else None,
    }
    manifest_path = version_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    latest_path = model_root / "latest.json"
    latest_path.write_text(
        json.dumps(
            {
                "symbol": resolved_symbol,
                "version": resolved_version,
                "manifest_path": str(manifest_path.resolve()),
                "updated_at": datetime.now(UTC).isoformat(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return {
        "symbol": resolved_symbol,
        "version": resolved_version,
        "artifact_root": str(model_root.resolve()),
        "artifact_path": str(manifest_path.resolve()),
        "profile_path": str(profile_path.resolve()),
        "latest_pointer_path": str(latest_path.resolve()),
        "latest_registry_path": latest_registry_path,
        "model_path": str(model_path.resolve()) if model_path else None,
    }


def load_versioned_model_bundle(
    config: BotConfig,
    symbol: str,
    version: str | None = None,
) -> DirectionModelBundle:
    resolved_symbol = str(symbol).upper()
    model_root = _resolve_artifact_root(config.model.artifact_root, resolved_symbol)

    manifest_path: Path | None = None
    resolved_version = version or config.model.inference_version
    if resolved_version:
        manifest_path = model_root / resolved_version / "manifest.json"
    else:
        latest_path = model_root / "latest.json"
        if not latest_path.exists():
            raise FileNotFoundError(
                f"trained model artifact is missing for {resolved_symbol}; run --train-model first"
            )
        latest_payload = json.loads(latest_path.read_text(encoding="utf-8"))
        manifest_text = str(latest_payload.get("manifest_path", "") or "")
        resolved_version = str(latest_payload.get("version", "") or "")
        manifest_path = Path(manifest_text) if manifest_text else model_root / resolved_version / "manifest.json"

    if manifest_path is None or not manifest_path.exists():
        raise FileNotFoundError(
            f"trained model artifact version {resolved_version} is unavailable for {resolved_symbol}"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    feature_columns = list(manifest.get("feature_columns") or [])
    model_type = str(manifest.get("model_type", "null") or "null").lower()
    profile = dict(manifest.get("profile") or {})
    qualification = manifest.get("qualification")
    registry_path = str(manifest.get("profile_path") or manifest.get("latest_registry_path") or "")

    if model_type == "null":
        model = NullDirectionModel(feature_columns=feature_columns, accuracy=float(manifest.get("accuracy", 0.5) or 0.5))
    elif model_type == "xgboost":
        model_path_text = str(manifest.get("model_path", "") or "")
        model_path = Path(model_path_text)
        if not model_path.exists():
            raise FileNotFoundError(
                f"stored model file for version {resolved_version} is missing for {resolved_symbol}"
            )
        model = XGBClassifier()
        model.load_model(str(model_path))
    else:
        raise RuntimeError(f"unsupported stored model type '{model_type}' for {resolved_symbol}")

    return DirectionModelBundle(
        model=model,
        feature_columns=feature_columns,
        accuracy=float(manifest.get("accuracy", 0.5) or 0.5),
        training_rows=int(manifest.get("training_rows", 0) or 0),
        profile=profile,
        qualification=qualification if isinstance(qualification, dict) else None,
        version=str(manifest.get("version", resolved_version) or resolved_version),
        artifact_path=str(manifest_path.resolve()),
        registry_path=registry_path or None,
    )


def evaluate_model_drift(
    recent_frame: pd.DataFrame,
    profile: dict[str, Any] | None,
    lookback_rows: int,
    max_feature_zscore: float,
    max_drifted_features: int,
) -> dict[str, Any]:
    if not profile or not profile.get("available"):
        return {
            "available": False,
            "ok": False,
            "reason": "model profile is unavailable",
        }

    feature_stats = profile.get("feature_stats") or {}
    reference_columns = [
        column
        for column in profile.get("feature_columns", [])
        if column in recent_frame.columns and column in feature_stats
    ]
    if not reference_columns:
        return {
            "available": False,
            "ok": False,
            "reason": "no shared feature columns are available for drift monitoring",
        }

    recent = recent_frame[reference_columns].tail(max(1, int(lookback_rows))).copy()
    drifted_features: list[dict[str, Any]] = []
    checked_features = 0
    max_abs_zscore = 0.0

    for column in reference_columns:
        series = pd.to_numeric(recent[column], errors="coerce").dropna()
        stats = feature_stats.get(column) or {}
        mean = stats.get("mean")
        std = stats.get("std")
        if series.empty or mean is None:
            continue
        recent_mean = float(series.mean())
        std_value = abs(float(std or 0.0))
        if std_value < 1e-9:
            abs_zscore = 0.0 if abs(recent_mean - float(mean)) < 1e-12 else float("inf")
        else:
            abs_zscore = abs(recent_mean - float(mean)) / std_value

        comparable_zscore = 999.0 if not np.isfinite(abs_zscore) else float(abs_zscore)
        max_abs_zscore = max(max_abs_zscore, comparable_zscore)
        checked_features += 1

        if comparable_zscore > float(max_feature_zscore):
            drifted_features.append(
                {
                    "feature": column,
                    "training_mean": _round_optional(mean),
                    "recent_mean": _round_optional(recent_mean),
                    "abs_zscore": round(comparable_zscore, 4),
                }
            )

    drifted_features.sort(key=lambda item: item["abs_zscore"], reverse=True)
    hard_limit = float(max_feature_zscore) * 2.0
    ok = checked_features > 0 and len(drifted_features) <= int(max_drifted_features) and max_abs_zscore <= hard_limit

    return {
        "available": checked_features > 0,
        "ok": ok,
        "checked_features": checked_features,
        "lookback_rows": max(1, int(lookback_rows)),
        "threshold_abs_zscore": float(max_feature_zscore),
        "hard_limit_abs_zscore": round(hard_limit, 4),
        "drifted_features_count": len(drifted_features),
        "max_drifted_features": int(max_drifted_features),
        "max_abs_zscore": round(max_abs_zscore, 4),
        "worst_features": drifted_features[:5],
    }


def train_direction_model(df: pd.DataFrame, config: BotConfig) -> DirectionModelBundle:
    X, y, sample_weight = prepare_training_frame(df, config)
    profile = build_model_profile(
        X,
        config,
        accuracy=0.5,
        training_rows=len(X),
    )
    class_counts = y.value_counts()
    if (
        len(X) < config.model.min_train_size
        or y.nunique() < 2
        or any(class_counts.get(label, 0) < config.model.min_samples_per_class for label in [0, 1])
    ):
        null = NullDirectionModel(feature_columns=list(X.columns))
        return DirectionModelBundle(
            model=null,
            feature_columns=list(X.columns),
            accuracy=0.5,
            training_rows=len(X),
            profile=profile,
        )

    X_train, X_test, y_train, y_test, w_train, w_test = train_test_split(
        X,
        y,
        sample_weight,
        test_size=config.model.test_size,
        shuffle=False,
    )

    train_counts = y_train.value_counts()
    scale_pos_weight = train_counts.get(0, 1) / max(train_counts.get(1, 1), 1)

    model = XGBClassifier(
        n_estimators=180,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=4,
        reg_lambda=1.2,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=config.model.random_state,
        scale_pos_weight=scale_pos_weight,
    )
    fit_kwargs = {}
    if config.model.use_sample_weights:
        fit_kwargs["sample_weight"] = w_train
    model.fit(X_train, y_train, **fit_kwargs)
    preds = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, preds, sample_weight=w_test))
    profile = build_model_profile(
        X,
        config,
        accuracy=accuracy,
        training_rows=len(X),
    )
    return DirectionModelBundle(
        model=model,
        feature_columns=list(X.columns),
        accuracy=accuracy,
        training_rows=len(X),
        profile=profile,
    )
