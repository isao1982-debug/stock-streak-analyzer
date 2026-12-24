from __future__ import annotations

import re

from src.models import NormalizationResult

MAX_TICKERS = 5
_JP_4DIGIT_RE = re.compile(r"^\d{4}$")
_SPLIT_RE = re.compile(r"[\n,、;\s]+")


def is_jp_ticker(ticker: str) -> bool:
    return ticker.upper().endswith(".T")


def normalize_single_ticker(token: str) -> str:
    cleaned = token.strip().upper()
    if not cleaned:
        return ""
    if _JP_4DIGIT_RE.match(cleaned):
        return f"{cleaned}.T"
    return cleaned


def parse_and_normalize_tickers(raw_text: str, max_count: int = MAX_TICKERS) -> NormalizationResult:
    """Parse comma/newline/whitespace separated tickers, normalize, deduplicate, and cap at max_count."""
    if not raw_text or not raw_text.strip():
        return NormalizationResult(accepted=[], excluded=[], overflow=False, raw_count=0)

    tokens = _SPLIT_RE.split(raw_text.strip())
    normalized_unique: list[str] = []
    seen: set[str] = set()

    for tok in tokens:
        norm = normalize_single_ticker(tok)
        if not norm:
            continue
        if norm not in seen:
            seen.add(norm)
            normalized_unique.append(norm)

    overflow = len(normalized_unique) > max_count
    accepted = normalized_unique[:max_count]
    excluded = normalized_unique[max_count:]

    return NormalizationResult(
        accepted=accepted,
        excluded=excluded,
        overflow=overflow,
        raw_count=len(normalized_unique),
    )
