from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import (
    FetchMeta,
    ForwardHorizonStats,
    RuleConfig,
    StreakEvent,
    TickerAnalysis,
)
from src.normalizer import is_jp_ticker

FORWARD_HORIZONS = (1, 5, 20)


def _safe_float(val: float | np.floating | None) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _align_benchmark_close(
    bench_df: pd.DataFrame | None,
    target_index: pd.DatetimeIndex,
) -> pd.Series | None:
    """Align benchmark Close series onto stock trading dates using forward-fill for holiday differences."""
    if bench_df is None or bench_df.empty or "Close" not in bench_df.columns:
        return None
    s = bench_df["Close"].dropna().sort_index()
    if s.empty:
        return None
    combined_idx = s.index.union(target_index).sort_values()
    aligned = s.reindex(combined_idx).ffill().reindex(target_index)
    return aligned


def _period_return_pct(series: pd.Series | None, base_pos: int, end_pos: int) -> float | None:
    if series is None or base_pos < 0 or end_pos >= len(series):
        return None
    base_val = _safe_float(series.iloc[base_pos])
    end_val = _safe_float(series.iloc[end_pos])
    if base_val is None or end_val is None or base_val <= 0:
        return None
    return ((end_val / base_val) - 1.0) * 100.0


def analyze_stock(
    ticker: str,
    df: pd.DataFrame,
    rule: RuleConfig,
    fetch_meta: FetchMeta,
    benchmarks: dict[str, pd.DataFrame | None],
    display_name: str | None = None,
) -> TickerAnalysis:
    """
    Detect consecutive daily return streaks >= rule.threshold_pct for >= rule.consecutive_days,
    and compute volume ratio, forward returns (+1d/+5d/+20d), and benchmark excess returns (^N225/^GSPC).
    """
    jp = is_jp_ticker(ticker)
    primary_bench = "^N225" if jp else "^GSPC"
    secondary_bench = "^GSPC" if jp else "^N225"
    currency = "¥" if jp else "$"

    work = df.copy().sort_index()
    work["Return"] = work["Close"].pct_change()
    work["VolMA20"] = work["Volume"].rolling(window=20, min_periods=20).mean()

    closes = work["Close"].to_numpy(dtype=float)
    volumes = work["Volume"].to_numpy(dtype=float)
    returns = work["Return"].to_numpy(dtype=float)
    vol_ma20 = work["VolMA20"].to_numpy(dtype=float)
    dates = work.index
    n = len(work)

    primary_series = _align_benchmark_close(benchmarks.get(primary_bench), dates)
    secondary_series = _align_benchmark_close(benchmarks.get(secondary_bench), dates)

    threshold = rule.threshold_pct / 100.0
    min_days = int(rule.consecutive_days)

    # Identify maximal contiguous runs where daily return >= threshold and length >= min_days
    raw_runs: list[tuple[int, int]] = []
    run_start: int | None = None
    for i in range(1, n):
        r = returns[i]
        cond = (not np.isnan(r)) and (r >= threshold - 1e-12)
        if cond:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None and (i - run_start) >= min_days:
                raw_runs.append((run_start, i - 1))
            run_start = None
    if run_start is not None and (n - run_start) >= min_days:
        raw_runs.append((run_start, n - 1))

    events: list[StreakEvent] = []
    for idx, (start_pos, end_pos) in enumerate(raw_runs, start=1):
        base_pos = start_pos - 1
        base_close = closes[base_pos]
        end_close = closes[end_pos]
        cum_ret_pct = ((end_close / base_close) - 1.0) * 100.0 if base_close > 0 else 0.0

        pre_20_vol = _safe_float(vol_ma20[base_pos])
        streak_vols = volumes[start_pos : end_pos + 1]
        streak_avg_vol = _safe_float(np.mean(streak_vols)) if len(streak_vols) > 0 else None

        if pre_20_vol is not None and pre_20_vol > 0 and streak_avg_vol is not None:
            vol_ratio: float | None = streak_avg_vol / pre_20_vol
        else:
            vol_ratio = None

        fwd_vals: dict[int, float | None] = {}
        for h in FORWARD_HORIZONS:
            if end_pos + h < n and end_close > 0:
                fwd_vals[h] = ((closes[end_pos + h] / end_close) - 1.0) * 100.0
            else:
                fwd_vals[h] = None

        p_bench_ret = _period_return_pct(primary_series, base_pos, end_pos)
        s_bench_ret = _period_return_pct(secondary_series, base_pos, end_pos)
        p_excess = (cum_ret_pct - p_bench_ret) if p_bench_ret is not None else None
        s_excess = (cum_ret_pct - s_bench_ret) if s_bench_ret is not None else None

        events.append(
            StreakEvent(
                index=idx,
                start_pos=start_pos,
                end_pos=end_pos,
                days=end_pos - start_pos + 1,
                start_date=dates[start_pos].strftime("%Y-%m-%d"),
                end_date=dates[end_pos].strftime("%Y-%m-%d"),
                start_prev_date=dates[base_pos].strftime("%Y-%m-%d"),
                cum_return_pct=cum_ret_pct,
                pre_20d_avg_volume=pre_20_vol,
                streak_avg_volume=streak_avg_vol,
                volume_ratio=vol_ratio,
                fwd_1d_pct=fwd_vals[1],
                fwd_5d_pct=fwd_vals[5],
                fwd_20d_pct=fwd_vals[20],
                primary_benchmark=primary_bench,
                primary_bench_return_pct=p_bench_ret,
                primary_excess_return_pct=p_excess,
                secondary_benchmark=secondary_bench,
                secondary_bench_return_pct=s_bench_ret,
                secondary_excess_return_pct=s_excess,
            )
        )

    # Aggregate forward return stats per horizon
    forward_stats: dict[int, ForwardHorizonStats] = {}
    attr_map = {1: "fwd_1d_pct", 5: "fwd_5d_pct", 20: "fwd_20d_pct"}
    for h in FORWARD_HORIZONS:
        vals = [getattr(e, attr_map[h]) for e in events if getattr(e, attr_map[h]) is not None]
        if vals:
            avg_r = float(np.mean(vals))
            win_r = (sum(1 for v in vals if v > 0) / len(vals)) * 100.0
            forward_stats[h] = ForwardHorizonStats(h, avg_r, win_r, len(vals))
        else:
            forward_stats[h] = ForwardHorizonStats(h, None, None, 0)

    valid_vol_ratios = [e.volume_ratio for e in events if e.volume_ratio is not None]
    avg_vol_ratio = float(np.mean(valid_vol_ratios)) if valid_vol_ratios else None

    valid_p_excess = [e.primary_excess_return_pct for e in events if e.primary_excess_return_pct is not None]
    avg_p_excess = float(np.mean(valid_p_excess)) if valid_p_excess else None

    valid_s_excess = [e.secondary_excess_return_pct for e in events if e.secondary_excess_return_pct is not None]
    avg_s_excess = float(np.mean(valid_s_excess)) if valid_s_excess else None

    latest_close = _safe_float(closes[-1]) if n > 0 else None
    latest_date = dates[-1].strftime("%Y-%m-%d") if n > 0 else None
    latest_20d_vol = _safe_float(vol_ma20[-1]) if n > 0 else None

    # Build lightweight chart records including aligned normalized benchmark
    p_base = _safe_float(primary_series.iloc[0]) if (primary_series is not None and len(primary_series) > 0) else None
    c_base = _safe_float(closes[0]) if n > 0 else None
    price_records: list[dict] = []
    for i in range(n):
        rec = {
            "date": dates[i].strftime("%Y-%m-%d"),
            "close": float(closes[i]),
            "volume": float(volumes[i]),
            "return_pct": None if np.isnan(returns[i]) else float(returns[i] * 100.0),
        }
        if primary_series is not None and p_base and p_base > 0 and c_base and c_base > 0:
            bv = _safe_float(primary_series.iloc[i])
            rec["bench_scaled"] = (bv / p_base) * c_base if bv is not None else None
        else:
            rec["bench_scaled"] = None
        price_records.append(rec)

    return TickerAnalysis(
        ticker=ticker,
        display_name=display_name or ticker,
        is_jp=jp,
        currency_symbol=currency,
        primary_benchmark=primary_bench,
        secondary_benchmark=secondary_bench,
        fetch_meta=fetch_meta,
        error=None,
        hit=len(events) > 0,
        hit_count=len(events),
        latest_close=latest_close,
        latest_date=latest_date,
        latest_20d_avg_volume=latest_20d_vol,
        avg_volume_ratio=avg_vol_ratio,
        avg_primary_excess_return_pct=avg_p_excess,
        avg_secondary_excess_return_pct=avg_s_excess,
        forward_stats=forward_stats,
        events=events,
        price_records=price_records,
    )
