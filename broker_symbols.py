from __future__ import annotations


def normalize_symbol_name(name: str) -> str:
    return "".join(ch for ch in str(name).upper() if ch.isalnum())


def build_symbol_candidates(symbol: str, aliases: list[str] | None = None) -> list[str]:
    raw_candidates = [symbol, *(aliases or [])]
    normalized = normalize_symbol_name(symbol)
    oil_markers = {"USOIL", "UKOIL", "WTI", "BRENT", "XTI", "XBR", "CL", "BRN", "OIL"}
    if any(marker in normalized for marker in oil_markers):
        raw_candidates.extend(
            [
                "USOIL",
                "WTI",
                "XTIUSD",
                "XTIUSD.",
                "XTIUSDm",
                "WTICOUSD",
                "USOilCash",
                "UKOIL",
                "BRENT",
                "XBRUSD",
                "XBRUSD.",
                "XBRUSDm",
                "BRN",
                "UKOilCash",
            ]
        )

    ordered: list[str] = []
    seen: set[str] = set()
    for candidate in raw_candidates:
        text = str(candidate or "").strip()
        if not text:
            continue
        key = text.upper()
        if key in seen:
            continue
        seen.add(key)
        ordered.append(text)
    return ordered


def resolve_mt5_symbol_name(mt5_module, symbol: str, aliases: list[str] | None = None) -> str:
    candidates = build_symbol_candidates(symbol, aliases)
    for candidate in candidates:
        if mt5_module.symbol_info(candidate) is not None:
            return candidate

    available = mt5_module.symbols_get()
    if not available:
        return symbol

    exact_normalized: dict[str, str] = {}
    available_names: list[str] = []
    for item in available:
        name = getattr(item, "name", None)
        if not name:
            continue
        available_names.append(name)
        exact_normalized.setdefault(normalize_symbol_name(name), name)

    for candidate in candidates:
        normalized_candidate = normalize_symbol_name(candidate)
        if normalized_candidate in exact_normalized:
            return exact_normalized[normalized_candidate]

    for candidate in candidates:
        normalized_candidate = normalize_symbol_name(candidate)
        for available_name in available_names:
            normalized_available = normalize_symbol_name(available_name)
            if normalized_candidate and normalized_candidate in normalized_available:
                return available_name

    return symbol
