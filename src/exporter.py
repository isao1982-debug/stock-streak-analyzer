from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict
from datetime import datetime, timezone

from src.models import RuleConfig, TickerAnalysis


def _round_or_none(val: float | None, ndigits: int = 2) -> float | None:
    return None if val is None else round(val, ndigits)


def build_export_rows(analyses: list[TickerAnalysis]) -> list[dict]:
    rows: list[dict] = []
    for a in analyses:
        if a.error:
            rows.append(
                {
                    "ticker": a.ticker,
                    "display_name": a.display_name,
                    "status": "エラー",
                    "error": a.error,
                    "judgment": "取得失敗",
                    "hit_count": None,
                    "latest_close": None,
                    "latest_20d_avg_volume": None,
                    "avg_volume_ratio": None,
                    "fwd_1d_avg_pct": None,
                    "fwd_1d_win_rate_pct": None,
                    "fwd_1d_n": 0,
                    "fwd_5d_avg_pct": None,
                    "fwd_5d_win_rate_pct": None,
                    "fwd_5d_n": 0,
                    "fwd_20d_avg_pct": None,
                    "fwd_20d_win_rate_pct": None,
                    "fwd_20d_n": 0,
                    "primary_benchmark": a.primary_benchmark,
                    "primary_excess_return_pct": None,
                    "secondary_benchmark": a.secondary_benchmark,
                    "secondary_excess_return_pct": None,
                    "fiscal_month": "対象外",
                    "ir_summary": "対象外",
                }
            )
            continue

        f1 = a.forward_stats.get(1)
        f5 = a.forward_stats.get(5)
        f20 = a.forward_stats.get(20)

        if a.hit and a.ir_summary is not None:
            fiscal_month = a.ir_summary.fiscal_month
            if a.ir_summary.available and a.ir_summary.items:
                ir_text = " | ".join(
                    f"[{it.date}] {it.title}: {it.summary}" for it in a.ir_summary.items[:3]
                )
            else:
                ir_text = a.ir_summary.message
        else:
            fiscal_month = "対象外（実績なし）"
            ir_text = "対象外（実績なし）"

        rows.append(
            {
                "ticker": a.ticker,
                "display_name": a.display_name,
                "status": "OK",
                "error": "",
                "judgment": "実績あり" if a.hit else "実績なし",
                "hit_count": a.hit_count,
                "latest_close": _round_or_none(a.latest_close, 2),
                "latest_20d_avg_volume": _round_or_none(a.latest_20d_avg_volume, 0),
                "avg_volume_ratio": _round_or_none(a.avg_volume_ratio, 2),
                "fwd_1d_avg_pct": _round_or_none(f1.avg_return_pct if f1 else None, 2),
                "fwd_1d_win_rate_pct": _round_or_none(f1.win_rate_pct if f1 else None, 1),
                "fwd_1d_n": f1.sample_count if f1 else 0,
                "fwd_5d_avg_pct": _round_or_none(f5.avg_return_pct if f5 else None, 2),
                "fwd_5d_win_rate_pct": _round_or_none(f5.win_rate_pct if f5 else None, 1),
                "fwd_5d_n": f5.sample_count if f5 else 0,
                "fwd_20d_avg_pct": _round_or_none(f20.avg_return_pct if f20 else None, 2),
                "fwd_20d_win_rate_pct": _round_or_none(f20.win_rate_pct if f20 else None, 1),
                "fwd_20d_n": f20.sample_count if f20 else 0,
                "primary_benchmark": a.primary_benchmark,
                "primary_excess_return_pct": _round_or_none(a.avg_primary_excess_return_pct, 2),
                "secondary_benchmark": a.secondary_benchmark,
                "secondary_excess_return_pct": _round_or_none(a.avg_secondary_excess_return_pct, 2),
                "fiscal_month": fiscal_month,
                "ir_summary": ir_text,
            }
        )
    return rows


def export_to_json_bytes(analyses: list[TickerAnalysis], rule: RuleConfig) -> bytes:
    summary_rows = build_export_rows(analyses)
    detail_items = []
    for a, row in zip(analyses, summary_rows):
        detail_items.append(
            {
                **row,
                "cache_source": a.fetch_meta.source,
                "fetched_at": a.fetch_meta.fetched_at,
                "events": [asdict(e) for e in a.events],
                "ir_items": [asdict(it) for it in (a.ir_summary.items if (a.hit and a.ir_summary) else [])],
            }
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "rule": {
            "threshold_pct": rule.threshold_pct,
            "consecutive_days": rule.consecutive_days,
        },
        "results": detail_items,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


def export_to_csv_bom_bytes(analyses: list[TickerAnalysis]) -> bytes:
    rows = build_export_rows(analyses)
    buf = io.StringIO()
    if rows:
        writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    # UTF-8 with BOM so Excel on Windows/Mac opens Japanese cleanly without mojibake
    return buf.getvalue().encode("utf-8-sig")
