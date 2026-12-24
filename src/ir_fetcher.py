from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote_plus

import feedparser
import requests
import yfinance as yf
from bs4 import BeautifulSoup

from src.fetcher import CACHE_DIR_DEFAULT, CACHE_TTL_SECONDS, _safe_filename, resolve_cache_dir
from src.models import IRItem, IRSummary
from src.normalizer import is_jp_ticker

IR_UNAVAILABLE_MSG = "IR情報を自動取得できませんでした（公式IRページを確認してください）"


def _strip_html(text: str) -> str:
    if not text:
        return ""
    cleaned = BeautifulSoup(text, "html.parser").get_text(" ", strip=True)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _truncate(text: str, limit: int = 160) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _format_timestamp(ts: int | float | str | None) -> str:
    if ts is None:
        return "日付不明"
    if isinstance(ts, (int, float)):
        try:
            return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        except Exception:
            return "日付不明"
    s = str(ts).strip()
    if not s:
        return "日付不明"
    # ISO 8601
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).strftime("%Y-%m-%d")
    except Exception:
        pass
    # RFC 2822 (RSS pubDate)
    try:
        return parsedate_to_datetime(s).strftime("%Y-%m-%d")
    except Exception:
        pass
    return s[:10]


def _extract_fiscal_month(ticker_obj: yf.Ticker) -> str:
    """Extract fiscal year-end month from yfinance metadata; return '未取得' if unavailable."""
    # 1. info dict (lastFiscalYearEnd / nextFiscalYearEnd)
    try:
        info = ticker_obj.info or {}
        for key in ("lastFiscalYearEnd", "nextFiscalYearEnd"):
            val = info.get(key)
            if isinstance(val, (int, float)) and val > 0:
                month = datetime.fromtimestamp(val, tz=timezone.utc).month
                return f"{month}月決算"
    except Exception:
        pass

    # 2. income_stmt columns (latest annual fiscal year-end date)
    try:
        stmt = ticker_obj.income_stmt
        if stmt is not None and not stmt.empty and len(stmt.columns) > 0:
            col0 = stmt.columns[0]
            if hasattr(col0, "month"):
                return f"{col0.month}月決算"
    except Exception:
        pass

    return "未取得"


def _parse_yf_news(raw_news: list[dict], max_items: int = 4) -> list[IRItem]:
    items: list[IRItem] = []
    for entry in raw_news or []:
        if not isinstance(entry, dict):
            continue
        # Modern yfinance (>= 0.2.50) nests details under entry["content"]
        content = entry.get("content") if isinstance(entry.get("content"), dict) else entry
        title = _strip_html(str(content.get("title") or ""))
        if not title:
            continue
        raw_summary = (
            content.get("summary")
            or content.get("description")
            or ""
        )
        summary = _truncate(_strip_html(str(raw_summary)), 160)
        if not summary:
            summary = f"公開記事タイトルに基づく要約情報（本文要約なし）。"
        pub_date = _format_timestamp(
            content.get("pubDate")
            or content.get("displayTime")
            or entry.get("providerPublishTime")
        )
        provider = content.get("provider")
        if isinstance(provider, dict):
            source = str(provider.get("displayName") or "")
        else:
            source = str(content.get("publisher") or entry.get("publisher") or "")
        canon = content.get("canonicalUrl")
        click = content.get("clickThroughUrl")
        url = ""
        if isinstance(canon, dict) and canon.get("url"):
            url = str(canon["url"])
        elif isinstance(click, dict) and click.get("url"):
            url = str(click["url"])
        elif content.get("link"):
            url = str(content["link"])

        items.append(
            IRItem(
                date=pub_date,
                title=title,
                summary=summary,
                source=source,
                url=url,
            )
        )
        if len(items) >= max_items:
            break
    return items


def _fetch_google_news_rss(ticker: str, display_name: str, max_items: int = 4) -> list[IRItem]:
    """Fallback public RSS feed for IR / disclosures / earnings releases."""
    jp = is_jp_ticker(ticker)
    code = ticker.replace(".T", "")
    if jp:
        base_q = display_name if (display_name and display_name != ticker) else code
        query = f"{base_q} {code} 決算 OR IR OR 適時開示"
        url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=ja&gl=JP&ceid=JP:ja"
    else:
        query = f"{ticker} earnings OR press release OR investor relations"
        url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"

    try:
        resp = requests.get(
            url,
            timeout=6,
            headers={"User-Agent": "Mozilla/5.0 (compatible; StockStreakAnalyzer/1.0)"},
        )
        if resp.status_code != 200:
            return []
        parsed = feedparser.parse(resp.text)
        items: list[IRItem] = []
        for entry in parsed.entries[:max_items]:
            title = _strip_html(str(entry.get("title") or ""))
            if not title:
                continue
            desc = _strip_html(str(entry.get("summary") or entry.get("description") or ""))
            # Avoid repeating identical title as summary
            if desc == title or not desc:
                summary = "公開RSS見出し（詳細は元記事・公式IRページをご参照ください）。"
            else:
                summary = _truncate(desc, 160)
            src_obj = entry.get("source")
            source = str(src_obj.get("title", "")) if isinstance(src_obj, dict) else "Google News RSS"
            items.append(
                IRItem(
                    date=_format_timestamp(entry.get("published") or entry.get("updated")),
                    title=title,
                    summary=summary,
                    source=source,
                    url=str(entry.get("link") or ""),
                )
            )
        return items
    except Exception:
        return []


def fetch_ir_summary(
    ticker: str,
    display_name: str = "",
    cache_dir: Path = CACHE_DIR_DEFAULT,
    ttl_seconds: int = CACHE_TTL_SECONDS,
    force_refresh: bool = False,
    max_items: int = 4,
) -> IRSummary:
    """Fetch fiscal month and recent IR/news summary for hit tickers with 12h disk cache & fallback."""
    cache_dir = resolve_cache_dir(cache_dir)
    cache_path = cache_dir / f"ir_{_safe_filename(ticker)}.json"

    cached_obj: IRSummary | None = None
    cached_ts: float = 0.0
    if cache_path.exists():
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            cached_ts = float(raw.get("ts", 0.0))
            cached_obj = IRSummary(
                ticker=ticker,
                fiscal_month=raw.get("fiscal_month", "未取得"),
                items=[IRItem(**it) for it in raw.get("items", [])],
                available=bool(raw.get("available", False)),
                message=raw.get("message", IR_UNAVAILABLE_MSG),
                cache_source="disk_cache",
            )
            if not force_refresh and (time.time() - cached_ts) < ttl_seconds:
                return cached_obj
        except Exception:
            cached_obj = None

    fiscal_month = "未取得"
    items: list[IRItem] = []

    try:
        tk = yf.Ticker(ticker)
        fiscal_month = _extract_fiscal_month(tk)
        try:
            items = _parse_yf_news(tk.news, max_items=max_items)
        except Exception:
            items = []
    except Exception:
        pass

    # If yfinance news returned nothing (common for some JP tickers), try public Google News RSS
    if not items:
        items = _fetch_google_news_rss(ticker, display_name, max_items=max_items)

    if items:
        summary = IRSummary(
            ticker=ticker,
            fiscal_month=fiscal_month,
            items=items,
            available=True,
            message="",
            cache_source="network",
        )
    elif cached_obj is not None and cached_obj.available:
        # Fallback to expired cache if live fetch failed
        cached_obj.cache_source = "expired_cache_fallback"
        if fiscal_month != "未取得":
            cached_obj.fiscal_month = fiscal_month
        return cached_obj
    else:
        summary = IRSummary(
            ticker=ticker,
            fiscal_month=fiscal_month,
            items=[],
            available=False,
            message=IR_UNAVAILABLE_MSG,
            cache_source="network",
        )

    try:
        payload = {
            "ts": time.time(),
            "fiscal_month": summary.fiscal_month,
            "available": summary.available,
            "message": summary.message,
            "items": [
                {
                    "date": it.date,
                    "title": it.title,
                    "summary": it.summary,
                    "source": it.source,
                    "url": it.url,
                }
                for it in summary.items
            ],
        }
        cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass

    return summary
