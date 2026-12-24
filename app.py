from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analyzer import analyze_stock
from src.exporter import export_to_csv_bom_bytes, export_to_json_bytes
from src.fetcher import (
    CACHE_DIR_DEFAULT,
    CACHE_TTL_SECONDS,
    fetch_price_history,
    fetch_ticker_display_name,
)
from src.ir_fetcher import fetch_ir_summary
from src.models import FetchMeta, RuleConfig, TickerAnalysis
from src.normalizer import is_jp_ticker, parse_and_normalize_tickers

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Stock Streak Analyzer",
    page_icon="▪",
    layout="wide",
    initial_sidebar_state="auto",
)

# Minimalist Dark UI CSS (optimized for OLED iPhone & Desktop)
st.markdown(
    """
    <style>
    /* Clean dark base & subtle chrome */
    #MainMenu, footer { visibility: hidden; }
    header[data-testid="stHeader"] {
        background: rgba(11, 15, 23, 0.85);
        backdrop-filter: blur(8px);
    }

    @media (max-width: 640px) {
        .block-container {
            padding-top: 2.8rem !important;
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
            padding-bottom: 3rem !important;
        }
        textarea, input[type="text"] {
            font-size: 16px !important;
        }
        .stButton > button, .stDownloadButton > button {
            min-height: 44px !important;
            font-size: 0.92rem !important;
            font-weight: 600 !important;
        }
    }

    .app-title {
        font-size: 1.28rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #f3f4f6;
        margin: 0 0 2px 0;
    }
    .app-sub {
        font-size: 0.8rem;
        color: #9ca3af;
        margin: 0 0 14px 0;
    }
    .sec-title {
        font-size: 0.82rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #9ca3af;
        margin: 22px 0 10px 0;
        padding-bottom: 6px;
        border-bottom: 1px solid #1f2937;
    }

    /* Single-layer minimal dark card (no nested box-in-box clutter) */
    .dark-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .card-top {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 8px;
    }
    .ticker-code {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 1.02rem;
        font-weight: 700;
        color: #f9fafb;
    }
    .ticker-name {
        font-size: 0.78rem;
        color: #9ca3af;
        margin-top: 2px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    .pill-hit {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        color: #34d399;
        background: rgba(52, 211, 153, 0.12);
        border: 1px solid rgba(52, 211, 153, 0.28);
        white-space: nowrap;
    }
    .pill-miss {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 500;
        color: #9ca3af;
        background: rgba(156, 163, 175, 0.10);
        border: 1px solid #1f2937;
        white-space: nowrap;
    }
    .pill-chip {
        display: inline-block;
        padding: 2px 8px;
        margin: 2px 5px 2px 0;
        border-radius: 6px;
        font-size: 0.78rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        color: #e5e7eb;
        background: #1a2234;
        border: 1px solid #28354d;
    }
    .pill-fiscal {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 500;
        color: #38bdf8;
        background: rgba(56, 189, 248, 0.10);
        border: 1px solid rgba(56, 189, 248, 0.25);
        white-space: nowrap;
    }

    /* Clean borderless metric grids inside dark cards */
    .metrics-2 {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 10px 14px;
        margin-top: 12px;
        padding-top: 12px;
        border-top: 1px solid #1f2937;
    }
    .m-label {
        font-size: 0.72rem;
        color: #9ca3af;
        margin-bottom: 2px;
    }
    .m-val {
        font-size: 0.96rem;
        font-weight: 600;
        color: #f3f4f6;
        font-variant-numeric: tabular-nums;
    }
    .m-foot {
        font-size: 0.72rem;
        color: #6b7280;
        margin-top: 10px;
    }

    .metrics-3 {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 8px;
        margin-top: 10px;
        padding-top: 10px;
        border-top: 1px solid #1f2937;
        text-align: center;
    }
    .m-sub {
        font-size: 0.72rem;
        color: #9ca3af;
        font-variant-numeric: tabular-nums;
        margin-top: 2px;
    }

    .pos { color: #34d399 !important; }
    .neg { color: #f87171 !important; }

    /* Minimal event list row */
    .event-row {
        padding: 11px 14px;
        border-radius: 10px;
        background: #111827;
        border: 1px solid #1f2937;
        margin-bottom: 8px;
    }
    .event-row-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        font-size: 0.84rem;
        font-weight: 600;
        color: #f3f4f6;
        font-variant-numeric: tabular-nums;
    }
    .event-row-meta {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 4px 12px;
        margin-top: 8px;
        padding-top: 8px;
        border-top: 1px solid #1f2937;
        font-size: 0.78rem;
        color: #9ca3af;
        font-variant-numeric: tabular-nums;
    }
    .event-row-meta strong {
        color: #e5e7eb;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Layer-1 Memory Cache (@st.cache_data, 12h) wrapping Layer-2 Disk CSV Cache
# ---------------------------------------------------------------------------
@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def cached_fetch_price(ticker: str, cache_dir_str: str, refresh_nonce: int):
    return fetch_price_history(
        ticker=ticker,
        cache_dir=Path(cache_dir_str),
        ttl_seconds=CACHE_TTL_SECONDS,
        force_refresh=(refresh_nonce > 0),
    )


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def cached_fetch_name(ticker: str, cache_dir_str: str) -> str:
    return fetch_ticker_display_name(ticker=ticker, cache_dir=Path(cache_dir_str))


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def cached_fetch_ir(ticker: str, display_name: str, cache_dir_str: str, refresh_nonce: int):
    return fetch_ir_summary(
        ticker=ticker,
        display_name=display_name,
        cache_dir=Path(cache_dir_str),
        ttl_seconds=CACHE_TTL_SECONDS,
        force_refresh=(refresh_nonce > 0),
    )


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------
def fmt_price(val: float | None, currency: str) -> str:
    if val is None:
        return "—"
    return f"¥{val:,.0f}" if currency == "¥" else f"${val:,.2f}"


def fmt_vol(val: float | None) -> str:
    if val is None:
        return "—"
    if val >= 1_000_000:
        return f"{val / 1_000_000:.2f}M"
    if val >= 1_000:
        return f"{val / 1_000:.1f}K"
    return f"{val:.0f}"


def fmt_pct(val: float | None, signed: bool = True) -> str:
    if val is None:
        return "—"
    prefix = "+" if (signed and val > 0) else ""
    return f"{prefix}{val:.2f}%"


def fmt_ratio(val: float | None) -> str:
    return "—" if val is None else f"{val:.2f}x"


def fmt_ttl(sec: int | None) -> str:
    if sec is None:
        return "—"
    if sec <= 0:
        return "期限切れキャッシュ"
    h = sec // 3600
    m = (sec % 3600) // 60
    return f"残 {h}h {m:02d}m"


def sign_cls(val: float | None) -> str:
    if val is None:
        return ""
    if val > 0:
        return "pos"
    if val < 0:
        return "neg"
    return ""


def build_price_chart(analysis: TickerAnalysis, show_benchmark: bool) -> go.Figure:
    records = analysis.price_records
    dates = [r["date"] for r in records]
    closes = [r["close"] for r in records]

    fig = go.Figure()

    # Subtle emerald highlight for achieved streak intervals
    for ev in analysis.events:
        fig.add_vrect(
            x0=ev.start_date,
            x1=ev.end_date,
            fillcolor="rgba(52, 211, 153, 0.14)",
            line_width=0,
            layer="below",
        )

    # Stock Close line (crisp sky-blue on dark)
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=closes,
            mode="lines",
            name=analysis.ticker,
            line=dict(color="#38bdf8", width=2.0),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.08)",
            hovertemplate="<b>%{x}</b><br>終値: "
            + ("¥%{y:,.0f}" if analysis.is_jp else "$%{y:,.2f}")
            + "<extra></extra>",
        )
    )

    # Optional benchmark overlay (subtle muted slate dotted line)
    if show_benchmark and any(r.get("bench_scaled") is not None for r in records):
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=[r.get("bench_scaled") for r in records],
                mode="lines",
                name=f"{analysis.primary_benchmark} 換算",
                line=dict(color="rgba(148, 163, 184, 0.65)", width=1.4, dash="dot"),
                hovertemplate="<b>%{x}</b><br>指数換算: %{y:,.1f}<extra></extra>",
            )
        )

    # Streak End-Date Markers
    if analysis.events:
        marker_dates = [ev.end_date for ev in analysis.events]
        marker_prices = [records[ev.end_pos]["close"] for ev in analysis.events]
        marker_texts = [f"#{ev.index}" for ev in analysis.events]
        marker_custom = [
            f"{ev.start_date} → {ev.end_date} ({ev.days}日)<br>"
            f"累積: {fmt_pct(ev.cum_return_pct)} / 出来高: {fmt_ratio(ev.volume_ratio)}<br>"
            f"対{ev.primary_benchmark}差: {fmt_pct(ev.primary_excess_return_pct)}"
            for ev in analysis.events
        ]
        fig.add_trace(
            go.Scatter(
                x=marker_dates,
                y=marker_prices,
                mode="markers+text",
                name="達成日",
                text=marker_texts,
                textposition="top center",
                textfont=dict(color="#34d399", size=11),
                marker=dict(
                    size=9,
                    color="#34d399",
                    line=dict(color="#0b0f17", width=1.5),
                ),
                customdata=marker_custom,
                hovertemplate="<b>達成日 %{x}</b><br>%{customdata}<extra></extra>",
            )
        )

    fig.update_layout(
        height=270,
        margin=dict(l=4, r=4, t=34, b=4),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        dragmode=False,
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#111827",
            bordercolor="#374151",
            font=dict(color="#f3f4f6", size=12),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color="#9ca3af", size=11),
        ),
        xaxis=dict(
            showgrid=False,
            title=None,
            tickfont=dict(color="#6b7280", size=11),
            zeroline=False,
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(255, 255, 255, 0.06)",
            title=None,
            automargin=True,
            tickfont=dict(color="#6b7280", size=11),
            zeroline=False,
        ),
    )
    return fig


def run_verification(
    tickers: list[str],
    rule: RuleConfig,
    refresh_nonce: int,
) -> tuple[list[TickerAnalysis], dict[str, FetchMeta]]:
    cache_dir_str = str(CACHE_DIR_DEFAULT)
    benchmarks: dict[str, pd.DataFrame | None] = {}
    bench_metas: dict[str, FetchMeta] = {}

    progress_bar = st.progress(0, text="市場指数を取得中...")
    total_steps = 2 + len(tickers)
    step = 0

    for bench_ticker in ("^N225", "^GSPC"):
        bdf, bmeta, _berr = cached_fetch_price(bench_ticker, cache_dir_str, refresh_nonce)
        benchmarks[bench_ticker] = bdf
        bench_metas[bench_ticker] = bmeta
        step += 1
        progress_bar.progress(step / total_steps, text=f"{bench_ticker} 完了 ({step}/{total_steps})")

    analyses: list[TickerAnalysis] = []
    for ticker in tickers:
        progress_bar.progress(
            step / total_steps,
            text=f"{ticker} を検証中 ({step + 1}/{total_steps})...",
        )
        df, meta, err = cached_fetch_price(ticker, cache_dir_str, refresh_nonce)
        if err or df is None:
            jp = is_jp_ticker(ticker)
            analyses.append(
                TickerAnalysis(
                    ticker=ticker,
                    display_name=ticker,
                    is_jp=jp,
                    currency_symbol="¥" if jp else "$",
                    primary_benchmark="^N225" if jp else "^GSPC",
                    secondary_benchmark="^GSPC" if jp else "^N225",
                    fetch_meta=meta,
                    error=err or f"{ticker}: データ取得に失敗しました",
                )
            )
        else:
            name = cached_fetch_name(ticker, cache_dir_str)
            res = analyze_stock(
                ticker=ticker,
                df=df,
                rule=rule,
                fetch_meta=meta,
                benchmarks=benchmarks,
                display_name=name,
            )
            if res.hit:
                res.ir_summary = cached_fetch_ir(ticker, name, cache_dir_str, refresh_nonce)
            analyses.append(res)
        step += 1

    progress_bar.progress(1.0, text="完了")
    progress_bar.empty()
    return analyses, bench_metas


# ---------------------------------------------------------------------------
# Session State
# ---------------------------------------------------------------------------
if "refresh_nonce" not in st.session_state:
    st.session_state.refresh_nonce = 0
if "analyses" not in st.session_state:
    st.session_state.analyses = None
if "bench_metas" not in st.session_state:
    st.session_state.bench_metas = {}
if "last_rule" not in st.session_state:
    st.session_state.last_rule = RuleConfig()
if "controls_expanded" not in st.session_state:
    st.session_state.controls_expanded = True
if "ticker_input_text" not in st.session_state:
    st.session_state.ticker_input_text = "7203"


# ---------------------------------------------------------------------------
# Sidebar (Minimal info + export; auto-collapsed on iPhone)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.caption("CACHE & RATE LIMIT")
    st.caption("メモリ 12h + ディスク 12h 二重キャッシュ")
    st.caption("429 指数バックオフ最大4回 / 期限切れフォールバック")
    if st.session_state.bench_metas:
        b_status = " / ".join(f"{k}: {v.source}" for k, v in st.session_state.bench_metas.items())
        st.caption(b_status)

    if st.session_state.analyses:
        st.divider()
        rule_for_export = st.session_state.last_rule
        ts_label = datetime.now().strftime("%Y%m%d_%H%M")
        st.download_button(
            label="JSON ダウンロード",
            data=export_to_json_bytes(st.session_state.analyses, rule_for_export),
            file_name=f"streak_analysis_{ts_label}.json",
            mime="application/json",
            width="stretch",
            key="dl_json_sidebar",
        )
        st.download_button(
            label="CSV (UTF-8 BOM)",
            data=export_to_csv_bom_bytes(st.session_state.analyses),
            file_name=f"streak_analysis_{ts_label}.csv",
            mime="text/csv",
            width="stretch",
            key="dl_csv_sidebar",
        )


# ---------------------------------------------------------------------------
# Minimal Header
# ---------------------------------------------------------------------------
active_rule_hdr: RuleConfig = st.session_state.last_rule
st.markdown(
    f'<div class="app-title">連続上昇ブレイクアウト検証</div>'
    f'<div class="app-sub">直近1年日足 ｜ 前日比 +{active_rule_hdr.threshold_pct:.1f}%以上 × {active_rule_hdr.consecutive_days}日連続</div>',
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Clean Collapsible Control Panel
# ---------------------------------------------------------------------------
preview_norm = parse_and_normalize_tickers(st.session_state.ticker_input_text)
summary_tickers = ", ".join(preview_norm.accepted) if preview_norm.accepted else "未入力"
expander_label = f"条件設定 — {summary_tickers}（+{active_rule_hdr.threshold_pct:.1f}% × {active_rule_hdr.consecutive_days}日）"

with st.expander(expander_label, expanded=st.session_state.controls_expanded):
    raw_tickers = st.text_area(
        "銘柄コード（最大5件・カンマまたは改行区切り）",
        key="ticker_input_text",
        height=72,
        placeholder="例: 7203, 6758, AAPL",
        help="4桁数字は自動で .T を補完します。",
    )

    norm_res = parse_and_normalize_tickers(raw_tickers)

    if norm_res.overflow:
        excluded_str = ", ".join(norm_res.excluded)
        st.warning(f"最大5件までです（6件目以降は除外: {excluded_str}）")

    if norm_res.accepted:
        chips_html = "".join(f'<span class="pill-chip">{t}</span>' for t in norm_res.accepted)
        st.markdown(chips_html, unsafe_allow_html=True)
    else:
        st.info("銘柄コードを1件以上入力してください（例: 7203）")

    sl_c1, sl_c2 = st.columns(2)
    with sl_c1:
        threshold_pct = st.slider(
            "上昇率閾値",
            min_value=0.5,
            max_value=10.0,
            value=2.0,
            step=0.5,
            format="+%.1f%%",
        )
    with sl_c2:
        consecutive_days = st.slider(
            "連続日数",
            min_value=2,
            max_value=7,
            value=3,
            step=1,
            format="%d日",
        )

    force_refresh = st.checkbox("キャッシュを無視して最新取得", value=False)

    verify_clicked = st.button(
        "検証する",
        type="primary",
        width="stretch",
        disabled=(len(norm_res.accepted) == 0),
    )


# Execute verification on click or initial launch
current_rule = RuleConfig(threshold_pct=threshold_pct, consecutive_days=consecutive_days)
if verify_clicked or (st.session_state.analyses is None and norm_res.accepted):
    if force_refresh and verify_clicked:
        st.session_state.refresh_nonce += 1
    nonce = st.session_state.refresh_nonce if force_refresh else 0
    analyses, bench_metas = run_verification(norm_res.accepted, current_rule, nonce)
    st.session_state.analyses = analyses
    st.session_state.bench_metas = bench_metas
    st.session_state.last_rule = current_rule
    st.session_state.controls_expanded = False
    st.rerun()


# ---------------------------------------------------------------------------
# Results Area
# ---------------------------------------------------------------------------
analyses: list[TickerAnalysis] = st.session_state.analyses or []
active_rule: RuleConfig = st.session_state.last_rule
valid_analyses = [a for a in analyses if a.error is None]
hit_analyses = [a for a in valid_analyses if a.hit]

if not analyses:
    st.stop()


# ---------------------------------------------------------------------------
# Summary Cards
# ---------------------------------------------------------------------------
st.markdown(
    f'<div class="sec-title">サマリー — 判定アリ {len(hit_analyses)} / {len(valid_analyses)} 銘柄</div>',
    unsafe_allow_html=True,
)

cols_per_row = min(len(analyses), 3)
for start_i in range(0, len(analyses), cols_per_row):
    row_items = analyses[start_i : start_i + cols_per_row]
    row_cols = st.columns(len(row_items))
    for col, a in zip(row_cols, row_items):
        with col:
            if a.error:
                st.error(a.error)
                continue

            pill = (
                f'<span class="pill-hit">実績あり {a.hit_count}回</span>'
                if a.hit
                else '<span class="pill-miss">実績なし</span>'
            )
            st.markdown(
                f'<div class="dark-card">'
                f'  <div class="card-top">'
                f'    <span class="ticker-code">{a.ticker}</span>'
                f'    {pill}'
                f'  </div>'
                f'  <div class="ticker-name">{a.display_name}</div>'
                f'  <div class="metrics-2">'
                f'    <div><div class="m-label">最新終値</div><div class="m-val">{fmt_price(a.latest_close, a.currency_symbol)}</div></div>'
                f'    <div><div class="m-label">20日平均出来高</div><div class="m-val">{fmt_vol(a.latest_20d_avg_volume)}</div></div>'
                f'    <div><div class="m-label">平均出来高倍率</div><div class="m-val">{fmt_ratio(a.avg_volume_ratio)}</div></div>'
                f'    <div><div class="m-label">対{a.primary_benchmark}超過</div><div class="m-val {sign_cls(a.avg_primary_excess_return_pct)}">{fmt_pct(a.avg_primary_excess_return_pct)}</div></div>'
                f'  </div>'
                f'  <div class="m-foot">{a.fetch_meta.source} · {fmt_ttl(a.fetch_meta.ttl_remaining_sec)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Forward Return Verification (+1d / +5d / +20d)
# ---------------------------------------------------------------------------
if valid_analyses:
    st.markdown('<div class="sec-title">達成後リターン検証</div>', unsafe_allow_html=True)
    fwd_view = st.segmented_control(
        "表示切替",
        options=["カード", "テーブル"],
        default="カード",
        label_visibility="collapsed",
        key="fwd_view_mode",
    )

    if fwd_view == "テーブル":
        fwd_rows = []
        for a in valid_analyses:
            f1, f5, f20 = a.forward_stats[1], a.forward_stats[5], a.forward_stats[20]
            fwd_rows.append(
                {
                    "銘柄": a.ticker,
                    "回数": a.hit_count,
                    "+1d平均": round(f1.avg_return_pct, 2) if f1.avg_return_pct is not None else None,
                    "+1d勝率": round(f1.win_rate_pct, 1) if f1.win_rate_pct is not None else None,
                    "+5d平均": round(f5.avg_return_pct, 2) if f5.avg_return_pct is not None else None,
                    "+5d勝率": round(f5.win_rate_pct, 1) if f5.win_rate_pct is not None else None,
                    "+20d平均": round(f20.avg_return_pct, 2) if f20.avg_return_pct is not None else None,
                    "+20d勝率": round(f20.win_rate_pct, 1) if f20.win_rate_pct is not None else None,
                    "n": f"{f1.sample_count}/{f5.sample_count}/{f20.sample_count}",
                }
            )
        st.dataframe(
            pd.DataFrame(fwd_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "+1d平均": st.column_config.NumberColumn(format="%.2f%%"),
                "+1d勝率": st.column_config.NumberColumn(format="%.1f%%"),
                "+5d平均": st.column_config.NumberColumn(format="%.2f%%"),
                "+5d勝率": st.column_config.NumberColumn(format="%.1f%%"),
                "+20d平均": st.column_config.NumberColumn(format="%.2f%%"),
                "+20d勝率": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )
    else:
        for a in valid_analyses:
            f1, f5, f20 = a.forward_stats[1], a.forward_stats[5], a.forward_stats[20]
            st.markdown(
                f'<div class="dark-card">'
                f'  <div class="card-top">'
                f'    <span class="ticker-code" style="font-size:0.94rem;">{a.ticker}</span>'
                f'    <span style="font-size:0.76rem;color:#9ca3af;">{a.display_name} · {a.hit_count}回</span>'
                f'  </div>'
                f'  <div class="metrics-3">'
                f'    <div>'
                f'      <div class="m-label">+1営業日</div>'
                f'      <div class="m-val {sign_cls(f1.avg_return_pct)}">{fmt_pct(f1.avg_return_pct)}</div>'
                f'      <div class="m-sub">{"—" if f1.win_rate_pct is None else f"勝率 {f1.win_rate_pct:.0f}%"} · n={f1.sample_count}</div>'
                f'    </div>'
                f'    <div>'
                f'      <div class="m-label">+5営業日</div>'
                f'      <div class="m-val {sign_cls(f5.avg_return_pct)}">{fmt_pct(f5.avg_return_pct)}</div>'
                f'      <div class="m-sub">{"—" if f5.win_rate_pct is None else f"勝率 {f5.win_rate_pct:.0f}%"} · n={f5.sample_count}</div>'
                f'    </div>'
                f'    <div>'
                f'      <div class="m-label">+20営業日</div>'
                f'      <div class="m-val {sign_cls(f20.avg_return_pct)}">{fmt_pct(f20.avg_return_pct)}</div>'
                f'      <div class="m-sub">{"—" if f20.win_rate_pct is None else f"勝率 {f20.win_rate_pct:.0f}%"} · n={f20.sample_count}</div>'
                f'    </div>'
                f'  </div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.caption("達成終了日基準。データ未確定の直近区間は除外（勝率 = リターン > 0）。")


# ---------------------------------------------------------------------------
# Chart & Streak Intervals (Per-Ticker Tabs)
# ---------------------------------------------------------------------------
if valid_analyses:
    st.markdown('<div class="sec-title">チャート・達成区間</div>', unsafe_allow_html=True)
    tabs = st.tabs([f"{a.ticker} ({a.hit_count})" for a in valid_analyses])
    for tab, a in zip(tabs, valid_analyses):
        with tab:
            show_bench = st.toggle(
                f"{a.primary_benchmark} 比較線",
                value=True,
                key=f"bench_toggle_{a.ticker}",
            )

            fig = build_price_chart(a, show_benchmark=show_bench)
            st.plotly_chart(
                fig,
                width="stretch",
                config={
                    "displayModeBar": False,
                    "scrollZoom": False,
                    "responsive": True,
                },
            )

            if a.events:
                ev_view = st.segmented_control(
                    "区間表示",
                    options=["カード", "テーブル"],
                    default="カード",
                    label_visibility="collapsed",
                    key=f"ev_view_{a.ticker}",
                )
                if ev_view == "テーブル":
                    ev_rows = []
                    for ev in a.events:
                        ev_rows.append(
                            {
                                "#": ev.index,
                                "開始日": ev.start_date,
                                "終了日": ev.end_date,
                                "日数": ev.days,
                                "累積(%)": round(ev.cum_return_pct, 2),
                                "前20日出来高": round(ev.pre_20d_avg_volume, 0)
                                if ev.pre_20d_avg_volume is not None
                                else None,
                                "出来高倍": round(ev.volume_ratio, 2)
                                if ev.volume_ratio is not None
                                else None,
                                f"対{ev.primary_benchmark}": round(ev.primary_excess_return_pct, 2)
                                if ev.primary_excess_return_pct is not None
                                else None,
                                f"対{ev.secondary_benchmark}": round(ev.secondary_excess_return_pct, 2)
                                if ev.secondary_excess_return_pct is not None
                                else None,
                                "+1d": round(ev.fwd_1d_pct, 2) if ev.fwd_1d_pct is not None else None,
                                "+5d": round(ev.fwd_5d_pct, 2) if ev.fwd_5d_pct is not None else None,
                                "+20d": round(ev.fwd_20d_pct, 2) if ev.fwd_20d_pct is not None else None,
                            }
                        )
                    st.dataframe(pd.DataFrame(ev_rows), width="stretch", hide_index=True)
                else:
                    for ev in a.events:
                        st.markdown(
                            f'<div class="event-row">'
                            f'  <div class="event-row-top">'
                            f'    <span>#{ev.index} {ev.start_date} → {ev.end_date} ({ev.days}日)</span>'
                            f'    <span class="pos">{fmt_pct(ev.cum_return_pct)}</span>'
                            f'  </div>'
                            f'  <div class="event-row-meta">'
                            f'    <div>出来高倍率 <strong>{fmt_ratio(ev.volume_ratio)}</strong></div>'
                            f'    <div>前20日出来高 <strong>{fmt_vol(ev.pre_20d_avg_volume)}</strong></div>'
                            f'    <div>対{ev.primary_benchmark} <strong class="{sign_cls(ev.primary_excess_return_pct)}">{fmt_pct(ev.primary_excess_return_pct)}</strong></div>'
                            f'    <div>対{ev.secondary_benchmark} <strong class="{sign_cls(ev.secondary_excess_return_pct)}">{fmt_pct(ev.secondary_excess_return_pct)}</strong></div>'
                            f'    <div style="grid-column:1 / -1;">+1d <strong>{fmt_pct(ev.fwd_1d_pct)}</strong> · +5d <strong>{fmt_pct(ev.fwd_5d_pct)}</strong> · +20d <strong>{fmt_pct(ev.fwd_20d_pct)}</strong></div>'
                            f'  </div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
            else:
                st.caption("直近1年間で条件を満たす達成区間はありませんでした。")


# ---------------------------------------------------------------------------
# Earnings Month & Recent IR Summary (Hit Tickers Only)
# ---------------------------------------------------------------------------
st.markdown('<div class="sec-title">決算月・直近IR要約（判定アリ限定）</div>', unsafe_allow_html=True)
if not hit_analyses:
    st.caption("判定アリ銘柄がないため対象外です。")
else:
    for a in hit_analyses:
        ir = a.ir_summary
        fiscal_label = ir.fiscal_month if ir else "未取得"
        with st.expander(
            f"{a.ticker} · {a.display_name}（{fiscal_label}）",
            expanded=(len(hit_analyses) == 1),
        ):
            st.markdown(
                f'<span class="pill-hit">判定アリ {a.hit_count}回</span> '
                f'<span class="pill-fiscal">{fiscal_label}</span>',
                unsafe_allow_html=True,
            )
            if ir is None or not ir.available or not ir.items:
                st.warning(
                    ir.message
                    if ir
                    else "IR情報を自動取得できませんでした（公式IRページを確認してください）"
                )
            else:
                for item in ir.items:
                    title_md = f"[{item.title}]({item.url})" if item.url else item.title
                    src_part = f" · {item.source}" if item.source else ""
                    st.markdown(f"**`{item.date}`** {title_md}{src_part}")
                    st.caption(item.summary)


# ---------------------------------------------------------------------------
# Minimal Export Bar
# ---------------------------------------------------------------------------
st.markdown('<div class="sec-title">エクスポート</div>', unsafe_allow_html=True)
ts_label = datetime.now().strftime("%Y%m%d_%H%M")
dl_c1, dl_c2 = st.columns(2)
with dl_c1:
    st.download_button(
        label="JSON",
        data=export_to_json_bytes(analyses, active_rule),
        file_name=f"streak_analysis_{ts_label}.json",
        mime="application/json",
        width="stretch",
        key="dl_json_main",
    )
with dl_c2:
    st.download_button(
        label="CSV (BOM付)",
        data=export_to_csv_bom_bytes(analyses),
        file_name=f"streak_analysis_{ts_label}.csv",
        mime="text/csv",
        width="stretch",
        key="dl_csv_main",
    )
