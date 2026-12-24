from __future__ import annotations

import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd
import yfinance as yf

from src.models import FetchMeta

import tempfile

CACHE_DIR_DEFAULT = Path(".cache_yfinance")
CACHE_TTL_SECONDS = 43200  # 12 hours
MAX_RETRIES = 4
MIN_TRADING_DAYS = 25


def resolve_cache_dir(cache_dir: Path = CACHE_DIR_DEFAULT) -> Path:
    """Ensure cache_dir is writable; fall back to system temp dir on read-only hosts."""
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir
    except OSError:
        fallback = Path(tempfile.gettempdir()) / ".cache_yfinance"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _safe_filename(ticker: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", ticker)


def _flatten_ohlcv(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Normalize yfinance output (handling MultiIndex columns in modern yfinance)."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        # yfinance >= 0.2.50 often returns MultiIndex (Price, Ticker) even for 1 ticker
        if ticker in out.columns.get_level_values(-1):
            out = out.xs(ticker, axis=1, level=-1)
        elif ticker in out.columns.get_level_values(0):
            out = out.xs(ticker, axis=1, level=0)
        else:
            out.columns = [col[0] if isinstance(col, tuple) else str(col) for col in out.columns]

    # Normalize column names
    out.columns = [str(c).strip() for c in out.columns]
    if "Close" not in out.columns:
        return pd.DataFrame()

    keep_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in out.columns]
    out = out[keep_cols].copy()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out.index.name = "Date"
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out = out.dropna(subset=["Close"])
    if "Volume" not in out.columns:
        out["Volume"] = 0.0
    out["Close"] = pd.to_numeric(out["Close"], errors="coerce")
    out["Volume"] = pd.to_numeric(out["Volume"], errors="coerce").fillna(0.0)
    out = out.dropna(subset=["Close"])
    return out


def _is_rate_limit_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "ratelimit" in name
        or "429" in msg
        or "too many requests" in msg
        or "rate limit" in msg
    )


def _read_disk_cache(csv_path: Path, meta_path: Path) -> tuple[pd.DataFrame | None, float | None, str | None]:
    if not csv_path.exists():
        return None, None, None
    try:
        df = pd.read_csv(csv_path, parse_dates=["Date"], index_col="Date")
        df = df.sort_index()
        fetched_ts: float | None = None
        fetched_iso: str | None = None
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            fetched_ts = float(meta.get("fetched_ts", csv_path.stat().st_mtime))
            fetched_iso = meta.get("fetched_at")
        else:
            fetched_ts = csv_path.stat().st_mtime
            fetched_iso = datetime.fromtimestamp(fetched_ts, tz=timezone.utc).isoformat()
        return df, fetched_ts, fetched_iso
    except Exception:
        return None, None, None


def _write_disk_cache(csv_path: Path, meta_path: Path, df: pd.DataFrame) -> str:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    to_save = df.copy()
    to_save.index.name = "Date"
    to_save.to_csv(csv_path, encoding="utf-8")
    now_ts = time.time()
    now_iso = datetime.fromtimestamp(now_ts, tz=timezone.utc).astimezone().isoformat(timespec="seconds")
    meta_path.write_text(
        json.dumps({"fetched_ts": now_ts, "fetched_at": now_iso, "rows": len(to_save)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return now_iso


def fetch_price_history(
    ticker: str,
    cache_dir: Path = CACHE_DIR_DEFAULT,
    ttl_seconds: int = CACHE_TTL_SECONDS,
    max_retries: int = MAX_RETRIES,
    inter_request_delay: float = 0.6,
    force_refresh: bool = False,
    downloader: Callable[..., pd.DataFrame] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[pd.DataFrame | None, FetchMeta, str | None]:
    """
    Fetch 1-year daily OHLCV for a single ticker with:
    1. Disk CSV cache (.cache_yfinance/, 12h TTL)
    2. Sequential polite delay + exponential backoff retry (up to 4 times) on 429/errors
    3. Expired disk cache fallback if all retries fail
    """
    cache_dir = resolve_cache_dir(cache_dir)
    safe = _safe_filename(ticker)
    csv_path = cache_dir / f"{safe}_1y_1d.csv"
    meta_path = cache_dir / f"{safe}_1y_1d.meta.json"

    cached_df, fetched_ts, fetched_iso = _read_disk_cache(csv_path, meta_path)
    now_ts = time.time()

    if not force_refresh and cached_df is not None and not cached_df.empty and fetched_ts is not None:
        age = now_ts - fetched_ts
        if age < ttl_seconds:
            if len(cached_df) < MIN_TRADING_DAYS:
                return (
                    None,
                    FetchMeta(ticker=ticker, source="disk_cache", fetched_at=fetched_iso),
                    f"{ticker}: 上場期間・データ日数が不足しています（取得日数: {len(cached_df)}日 / 必要: {MIN_TRADING_DAYS}日以上）",
                )
            return (
                cached_df,
                FetchMeta(
                    ticker=ticker,
                    source="disk_cache",
                    fetched_at=fetched_iso,
                    ttl_remaining_sec=int(ttl_seconds - age),
                    note="ディスクキャッシュ利用",
                ),
                None,
            )

    dl = downloader or yf.download
    last_error: str = ""
    retries_used = 0

    for attempt in range(max_retries):
        if attempt == 0 and inter_request_delay > 0:
            sleep_fn(inter_request_delay + random.uniform(0.05, 0.25))
        elif attempt > 0:
            retries_used = attempt
            # Exponential backoff with jitter (especially for 429)
            backoff = (2.0 ** attempt) + random.uniform(0.3, 1.1)
            sleep_fn(backoff)

        try:
            raw = dl(
                ticker,
                period="1y",
                interval="1d",
                auto_adjust=True,
                threads=False,
                progress=False,
            )
            df = _flatten_ohlcv(raw, ticker)
            if df.empty:
                last_error = f"{ticker}: 価格データを取得できませんでした（ティッカー不存在または一時的な取得制限）"
                # Retry once more in case Yahoo silently returned empty on 429
                continue

            fetched_at = _write_disk_cache(csv_path, meta_path, df)
            if len(df) < MIN_TRADING_DAYS:
                return (
                    None,
                    FetchMeta(ticker=ticker, source="network", fetched_at=fetched_at, retries_used=retries_used),
                    f"{ticker}: 上場期間・データ日数が不足しています（取得日数: {len(df)}日 / 必要: {MIN_TRADING_DAYS}日以上）",
                )

            return (
                df,
                FetchMeta(
                    ticker=ticker,
                    source="network",
                    fetched_at=fetched_at,
                    ttl_remaining_sec=ttl_seconds,
                    retries_used=retries_used,
                    note=f"yfinance新規取得（リトライ{retries_used}回）" if retries_used else "yfinance新規取得",
                ),
                None,
            )
        except Exception as exc:
            if _is_rate_limit_error(exc):
                last_error = f"{ticker}: 429レート制限（Too Many Requests）が発生しました"
            else:
                last_error = f"{ticker}: 取得エラー ({type(exc).__name__}: {exc})"

    # All retries exhausted -> fallback to expired disk cache if available
    if cached_df is not None and not cached_df.empty and len(cached_df) >= MIN_TRADING_DAYS:
        return (
            cached_df,
            FetchMeta(
                ticker=ticker,
                source="expired_cache_fallback",
                fetched_at=fetched_iso,
                ttl_remaining_sec=0,
                retries_used=max_retries,
                note="リトライ失敗のため期限切れキャッシュをフォールバック利用",
            ),
            None,
        )

    return (
        None,
        FetchMeta(ticker=ticker, source="error", retries_used=max_retries, note=last_error),
        last_error or f"{ticker}: データ取得に失敗しました",
    )


def fetch_ticker_display_name(
    ticker: str,
    cache_dir: Path = CACHE_DIR_DEFAULT,
    ttl_seconds: int = CACHE_TTL_SECONDS,
) -> str:
    """Best-effort cached display name lookup without failing analysis."""
    cache_dir = resolve_cache_dir(cache_dir)
    safe = _safe_filename(ticker)
    path = cache_dir / f"{safe}_name.json"
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if time.time() - float(data.get("ts", 0)) < ttl_seconds * 4:
                return str(data.get("name") or ticker)
        except Exception:
            pass
    try:
        info = yf.Ticker(ticker).info or {}
        name = info.get("shortName") or info.get("longName") or ticker
        path.write_text(json.dumps({"ts": time.time(), "name": name}, ensure_ascii=False), encoding="utf-8")
        return str(name)
    except Exception:
        return ticker
