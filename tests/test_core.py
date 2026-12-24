from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analyzer import analyze_stock
from src.exporter import export_to_csv_bom_bytes, export_to_json_bytes
from src.fetcher import fetch_price_history
from src.models import FetchMeta, IRItem, IRSummary, RuleConfig
from src.normalizer import parse_and_normalize_tickers


def _make_sample_df(
    n_days: int = 80,
    base_price: float = 1000.0,
    base_vol: float = 100_000.0,
    rally_start: int | None = 30,
    rally_rets: list[float] | None = None,
    rally_vol_mult: float = 2.0,
) -> pd.DataFrame:
    dates = pd.bdate_range(end="2026-12-23", periods=n_days)
    closes = [base_price]
    vols = [base_vol]
    rally_map = {}
    if rally_start is not None and rally_rets:
        for k, r in enumerate(rally_rets):
            rally_map[rally_start + k] = r

    for i in range(1, n_days):
        if i in rally_map:
            r = rally_map[i]
            v = base_vol * rally_vol_mult
        else:
            r = 0.002  # steady +0.2%
            v = base_vol
        closes.append(closes[-1] * (1.0 + r))
        vols.append(v)

    return pd.DataFrame(
        {"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": vols},
        index=dates,
    )


def test_normalizer_trim_upper_jp_and_5_limit():
    raw = " 7203 , aapl\n6758.t  7203\n9984, 7974, nvda "
    res = parse_and_normalize_tickers(raw)
    assert res.accepted == ["7203.T", "AAPL", "6758.T", "9984.T", "7974.T"]
    assert res.excluded == ["NVDA"]
    assert res.overflow is True
    assert res.raw_count == 6


def test_analyzer_streak_volume_ratio_forward_and_benchmark():
    # Rally at idx 30, 31, 32 (+3%, +3%, +3%) with 2.5x volume
    df = _make_sample_df(
        n_days=60,
        rally_start=30,
        rally_rets=[0.03, 0.03, 0.03],
        rally_vol_mult=2.5,
    )
    # Also add a very recent rally at idx 55, 56, 57 where +5d and +20d are unconfirmed
    df_arr_c = df["Close"].to_numpy(copy=True)
    df_arr_v = df["Volume"].to_numpy(copy=True)
    for k in range(3):
        idx = 55 + k
        df_arr_c[idx] = df_arr_c[idx - 1] * 1.025
        df_arr_v[idx] = 150_000.0
    for idx in range(58, 60):
        df_arr_c[idx] = df_arr_c[idx - 1] * 1.005
    df["Close"] = df_arr_c
    df["Volume"] = df_arr_v

    bench_n225 = _make_sample_df(n_days=60, base_price=38000.0, rally_start=None)
    bench_gspc = _make_sample_df(n_days=60, base_price=5800.0, rally_start=None)

    meta = FetchMeta(ticker="7203.T", source="disk_cache")
    res = analyze_stock(
        ticker="7203.T",
        df=df,
        rule=RuleConfig(threshold_pct=2.0, consecutive_days=3),
        fetch_meta=meta,
        benchmarks={"^N225": bench_n225, "^GSPC": bench_gspc},
        display_name="Toyota",
    )

    assert res.hit is True
    assert res.hit_count == 2
    assert res.primary_benchmark == "^N225"
    assert res.secondary_benchmark == "^GSPC"

    ev1, ev2 = res.events
    assert ev1.start_pos == 30 and ev1.end_pos == 32 and ev1.days == 3
    expected_cum = (1.03**3 - 1.0) * 100.0
    assert ev1.cum_return_pct == pytest.approx(expected_cum, rel=1e-4)
    assert ev1.volume_ratio == pytest.approx(2.5, rel=1e-4)
    assert ev1.fwd_1d_pct is not None
    assert ev1.fwd_5d_pct is not None
    assert ev1.fwd_20d_pct is not None
    assert ev1.primary_excess_return_pct is not None
    assert ev1.secondary_excess_return_pct is not None

    # Second event at 55..57 (total len 60 => indices 0..59 => +1d at 58 exists, +5d and +20d are None)
    assert ev2.start_pos == 55 and ev2.end_pos == 57
    assert ev2.fwd_1d_pct is not None
    assert ev2.fwd_5d_pct is None
    assert ev2.fwd_20d_pct is None

    assert res.forward_stats[1].sample_count == 2
    assert res.forward_stats[5].sample_count == 1
    assert res.forward_stats[20].sample_count == 1


def test_analyzer_zero_volume_no_crash():
    df = _make_sample_df(n_days=50, base_vol=0.0, rally_start=25, rally_rets=[0.03, 0.03, 0.03])
    res = analyze_stock(
        ticker="AAPL",
        df=df,
        rule=RuleConfig(threshold_pct=2.0, consecutive_days=3),
        fetch_meta=FetchMeta(ticker="AAPL", source="network"),
        benchmarks={"^N225": None, "^GSPC": None},
    )
    assert res.hit is True
    assert res.events[0].volume_ratio is None
    assert res.avg_volume_ratio is None
    assert res.primary_benchmark == "^GSPC"


def test_fetcher_disk_cache_retry_and_expired_fallback(tmp_path: Path):
    sample_df = _make_sample_df(n_days=40)
    calls = {"count": 0}

    def flaky_downloader(ticker, **kwargs):
        calls["count"] += 1
        if calls["count"] < 3:
            raise RuntimeError("429 Too Many Requests")
        return sample_df

    # 1. Succeeds on 3rd attempt (2 retries) and writes disk cache
    df1, meta1, err1 = fetch_price_history(
        "7203.T",
        cache_dir=tmp_path,
        ttl_seconds=43200,
        inter_request_delay=0.0,
        downloader=flaky_downloader,
        sleep_fn=lambda _: None,
    )
    assert err1 is None and df1 is not None
    assert meta1.source == "network"
    assert meta1.retries_used == 2

    # 2. Second call hits fresh disk cache without invoking downloader
    calls_before = calls["count"]
    df2, meta2, err2 = fetch_price_history(
        "7203.T",
        cache_dir=tmp_path,
        ttl_seconds=43200,
        inter_request_delay=0.0,
        downloader=flaky_downloader,
        sleep_fn=lambda _: None,
    )
    assert err2 is None and df2 is not None
    assert meta2.source == "disk_cache"
    assert calls["count"] == calls_before

    # 3. Expire cache & make downloader always fail with 429 => fallback to expired cache
    def always_429(ticker, **kwargs):
        raise RuntimeError("429 Too Many Requests")

    df3, meta3, err3 = fetch_price_history(
        "7203.T",
        cache_dir=tmp_path,
        ttl_seconds=0,
        inter_request_delay=0.0,
        downloader=always_429,
        sleep_fn=lambda _: None,
    )
    assert err3 is None and df3 is not None
    assert meta3.source == "expired_cache_fallback"


def test_export_json_and_csv_bom():
    df = _make_sample_df(n_days=50, rally_start=25, rally_rets=[0.03, 0.03, 0.03])
    res = analyze_stock(
        ticker="7203.T",
        df=df,
        rule=RuleConfig(2.0, 3),
        fetch_meta=FetchMeta(ticker="7203.T", source="disk_cache"),
        benchmarks={"^N225": _make_sample_df(50, 38000.0, rally_start=None), "^GSPC": None},
        display_name="トヨタ自動車",
    )
    res.ir_summary = IRSummary(
        ticker="7203.T",
        fiscal_month="3月決算",
        items=[IRItem(date="2026-11-06", title="決算短信", summary="営業利益が堅調に推移")],
        available=True,
        message="",
    )

    json_bytes = export_to_json_bytes([res], RuleConfig(2.0, 3))
    parsed = json.loads(json_bytes.decode("utf-8"))
    assert parsed["rule"]["threshold_pct"] == 2.0
    assert parsed["results"][0]["ticker"] == "7203.T"
    assert parsed["results"][0]["fiscal_month"] == "3月決算"

    csv_bytes = export_to_csv_bom_bytes([res])
    # Verify UTF-8 BOM
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    csv_text = csv_bytes.decode("utf-8-sig")
    assert "7203.T" in csv_text
    assert "トヨタ自動車" in csv_text
    assert "3月決算" in csv_text
