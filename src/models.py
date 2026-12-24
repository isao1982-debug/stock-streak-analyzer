from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RuleConfig:
    threshold_pct: float = 2.0
    consecutive_days: int = 3


@dataclass(frozen=True)
class NormalizationResult:
    accepted: list[str]
    excluded: list[str]
    overflow: bool
    raw_count: int


@dataclass
class FetchMeta:
    ticker: str
    source: str  # "disk_cache" | "network" | "expired_cache_fallback" | "error"
    fetched_at: str | None = None
    ttl_remaining_sec: int | None = None
    retries_used: int = 0
    note: str = ""


@dataclass
class StreakEvent:
    index: int
    start_pos: int
    end_pos: int
    days: int
    start_date: str
    end_date: str
    start_prev_date: str
    cum_return_pct: float
    pre_20d_avg_volume: float | None
    streak_avg_volume: float | None
    volume_ratio: float | None
    fwd_1d_pct: float | None
    fwd_5d_pct: float | None
    fwd_20d_pct: float | None
    primary_benchmark: str
    primary_bench_return_pct: float | None
    primary_excess_return_pct: float | None
    secondary_benchmark: str
    secondary_bench_return_pct: float | None
    secondary_excess_return_pct: float | None


@dataclass
class ForwardHorizonStats:
    horizon_days: int
    avg_return_pct: float | None
    win_rate_pct: float | None
    sample_count: int


@dataclass
class IRItem:
    date: str
    title: str
    summary: str
    source: str = ""
    url: str = ""


@dataclass
class IRSummary:
    ticker: str
    fiscal_month: str = "未取得"
    items: list[IRItem] = field(default_factory=list)
    available: bool = False
    message: str = "IR情報を自動取得できませんでした（公式IRページを確認してください）"
    cache_source: str = ""


@dataclass
class TickerAnalysis:
    ticker: str
    display_name: str
    is_jp: bool
    currency_symbol: str
    primary_benchmark: str
    secondary_benchmark: str
    fetch_meta: FetchMeta
    error: str | None = None
    hit: bool = False
    hit_count: int = 0
    latest_close: float | None = None
    latest_date: str | None = None
    latest_20d_avg_volume: float | None = None
    avg_volume_ratio: float | None = None
    avg_primary_excess_return_pct: float | None = None
    avg_secondary_excess_return_pct: float | None = None
    forward_stats: dict[int, ForwardHorizonStats] = field(default_factory=dict)
    events: list[StreakEvent] = field(default_factory=list)
    ir_summary: IRSummary | None = None
    price_records: list[dict[str, Any]] = field(default_factory=list)
