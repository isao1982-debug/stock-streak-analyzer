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
# Page Configuration (initial_sidebar_state="auto": collapsed on iPhone, open on desktop)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="連続上昇ブレイクアウト検証ツール",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="auto",
)

# Mobile-first & theme-adaptive CSS (works in both iOS Light & Dark modes)
st.markdown(
    """
    <style>
    /* Mobile viewport polish (iPhone 375px-430px) */
    @media (max-width: 640px) {
        .block-container {
            padding-top: 2.6rem !important;
            padding-left: 0.75rem !important;
            padding-right: 0.75rem !important;
            padding-bottom: 3rem !important;
        }
        h1 {
            font-size: 1.38rem !important;
            line-height: 1.3 !important;
        }
        h2, h3 {
            font-size: 1.08rem !important;
            line-height: 1.35 !important;
        }
        /* Prevent iOS Safari auto-zoom on inputs (<16px triggers zoom) */
        textarea, input[type="text"] {
            font-size: 16px !important;
        }
        /* Comfortable thumb tap target for buttons */
        .stButton > button, .stDownloadButton > button {
            min-height: 46px !important;
            font-size: 0.95rem !important;
            font-weight: 600 !important;
        }
    }

    .ticker-chip {
        display: inline-block;
        padding: 3px 9px;
        margin: 2px 4px 2px 0;
        border-radius: 8px;
        font-size: 0.82rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-weight: 600;
        border: 1px solid rgba(128, 128, 128, 0.35);
        background: rgba(128, 128, 128, 0.10);
    }
    .badge-hit {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        background: rgba(16, 185, 129, 0.16);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.40);
        white-space: nowrap;
    }
    .badge-miss {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(148, 163, 184, 0.16);
        color: #64748b;
        border: 1px solid rgba(148, 163, 184, 0.35);
        white-space: nowrap;
    }
    .badge-fiscal {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(37, 99, 235, 0.14);
        color: #2563eb;
        border: 1px solid rgba(37, 99, 235, 0.35);
        white-space: nowrap;
    }

    /* Compact responsive 2x2 KPI grid inside each ticker summary card */
    .kpi-grid-2 {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 8px;
        margin-top: 8px;
    }
    .kpi-box {
        padding: 8px 10px;
        border-radius: 10px;
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
    }
    .kpi-label {
        font-size: 0.75rem;
        opacity: 0.75;
        margin-bottom: 2px;
    }
    .kpi-val {
        font-size: 0.96rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
    }
    .val-pos { color: #10b981; }
    .val-neg { color: #ef4444; }

    /* Compact 3-column forward return grid (+1d / +5d / +20d) for iPhone readability */
    .fwd-grid-3 {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 6px;
        margin-top: 8px;
    }
    .fwd-box {
        padding: 8px 6px;
        border-radius: 10px;
        text-align: center;
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
    }
    .fwd-horizon {
        font-size: 0.75rem;
        font-weight: 700;
        opacity: 0.75;
    }
    .fwd-ret {
        font-size: 0.95rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        margin-top: 2px;
    }
    .fwd-sub {
        font-size: 0.74rem;
        opacity: 0.75;
        font-variant-numeric: tabular-nums;
    }

    /* Compact streak event card for iPhone */
    .event-card {
        padding: 10px 12px;
        border-radius: 10px;
        margin-bottom: 8px;
        background: rgba(128, 128, 128, 0.06);
        border: 1px solid rgba(128, 128, 128, 0.22);
    }
    .event-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
        font-size: 0.85rem;
        font-weight: 700;
    }
    .event-meta {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 4px 10px;
        margin-top: 6px;
        font-size: 0.8rem;
        font-variant-numeric: tabular-nums;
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
        return "期限切れフォールバック"
    h = sec // 3600
    m = (sec % 3600) // 60
    return f"残 {h}h {m:02d}m"


def val_color_class(val: float | None) -> str:
    if val is None:
        return ""
    if val > 0:
        return "val-pos"
    if val < 0:
        return "val-neg"
    return ""


def build_price_chart(analysis: TickerAnalysis, show_benchmark: bool) -> go.Figure:
    records = analysis.price_records
    dates = [r["date"] for r in records]
    closes = [r["close"] for r in records]

    fig = go.Figure()

    # Highlight each streak span
    for ev in analysis.events:
        fig.add_vrect(
            x0=ev.start_date,
            x1=ev.end_date,
            fillcolor="rgba(16, 185, 129, 0.18)",
            line_width=0,
            layer="below",
        )

    # Stock Close line
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=closes,
            mode="lines",
            name=f"{analysis.ticker}",
            line=dict(color="#2563eb", width=2.2),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.08)",
            hovertemplate="<b>%{x}</b><br>終値: "
            + ("¥%{y:,.0f}" if analysis.is_jp else "$%{y:,.2f}")
            + "<extra></extra>",
        )
    )

    # Optional normalized benchmark overlay
    if show_benchmark and any(r.get("bench_scaled") is not None for r in records):
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=[r.get("bench_scaled") for r in records],
                mode="lines",
                name=f"{analysis.primary_benchmark}換算",
                line=dict(color="#f59e0b", width=1.6, dash="dot"),
                hovertemplate="<b>%{x}</b><br>指数換算: %{y:,.1f}<extra></extra>",
            )
        )

    # Streak End-Date Markers
    if analysis.events:
        marker_dates = [ev.end_date for ev in analysis.events]
        marker_prices = [records[ev.end_pos]["close"] for ev in analysis.events]
        marker_texts = [f"#{ev.index}" for ev in analysis.events]
        marker_custom = [
            f"期間: {ev.start_date}→{ev.end_date} ({ev.days}日)<br>"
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
                marker=dict(
                    size=10,
                    color="#10b981",
                    line=dict(color="#ffffff", width=1.5),
                ),
                customdata=marker_custom,
                hovertemplate="<b>達成最終日 %{x}</b><br>%{customdata}<extra></extra>",
            )
        )

    # Mobile-friendly layout: dragmode=False prevents fighting iPhone vertical page scroll
    fig.update_layout(
        height=290,
        margin=dict(l=8, r=8, t=38, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        dragmode=False,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11),
        ),
        xaxis=dict(showgrid=False, title=None, tickfont=dict(size=11)),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(128,128,128,0.18)",
            title=None,
            automargin=True,
            tickfont=dict(size=11),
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

    progress_bar = st.progress(0, text="市場指数（^N225 / ^GSPC）を取得中...")
    total_steps = 2 + len(tickers)
    step = 0

    for bench_ticker in ("^N225", "^GSPC"):
        bdf, bmeta, _berr = cached_fetch_price(bench_ticker, cache_dir_str, refresh_nonce)
        benchmarks[bench_ticker] = bdf
        bench_metas[bench_ticker] = bmeta
        step += 1
        progress_bar.progress(step / total_steps, text=f"指数 {bench_ticker} 完了 ({step}/{total_steps})")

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
            # Fetch fiscal month & IR summary ONLY for hit tickers
            if res.hit:
                res.ir_summary = cached_fetch_ir(ticker, name, cache_dir_str, refresh_nonce)
            analyses.append(res)
        step += 1

    progress_bar.progress(1.0, text="検証完了")
    progress_bar.empty()
    return analyses, bench_metas


# ---------------------------------------------------------------------------
# Session State Initialization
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
# Sidebar: Cache Status, Guide & Quick Export (collapsed by default on iPhone)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ℹ️ システム情報・出力")
    with st.container(border=True):
        st.markdown("**キャッシュ＆429保護**")
        st.caption("• 二重キャッシュ: メモリ(12h) + `.cache_yfinance/`(12h)")
        st.caption("• 銘柄ごと順次取得 + 指数バックオフ最大4回")
        st.caption("• 全滅時は期限切れディスクキャッシュへ自動フォールバック")
        if st.session_state.bench_metas:
            b_status = " / ".join(
                f"{k}: {v.source}" for k, v in st.session_state.bench_metas.items()
            )
            st.caption(f"• 市場指数: {b_status}")

    st.caption(
        "iPhoneでも片手で操作しやすいよう、銘柄入力と判定ルール設定はメイン画面上部のパネルに配置しています。"
    )

    if st.session_state.analyses:
        st.divider()
        st.markdown("**検証結果エクスポート**")
        rule_for_export = st.session_state.last_rule
        ts_label = datetime.now().strftime("%Y%m%d_%H%M")
        st.download_button(
            label="⬇ JSON をダウンロード",
            data=export_to_json_bytes(st.session_state.analyses, rule_for_export),
            file_name=f"streak_analysis_{ts_label}.json",
            mime="application/json",
            width="stretch",
            key="dl_json_sidebar",
        )
        st.download_button(
            label="⬇ CSV (UTF-8 BOM付)",
            data=export_to_csv_bom_bytes(st.session_state.analyses),
            file_name=f"streak_analysis_{ts_label}.csv",
            mime="text/csv",
            width="stretch",
            key="dl_csv_sidebar",
        )


# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.title("📈 連続上昇ブレイクアウト検証")

# ---------------------------------------------------------------------------
# Mobile-First Top Control Panel (No need to open/close sidebar on iPhone!)
# ---------------------------------------------------------------------------
preview_norm = parse_and_normalize_tickers(st.session_state.ticker_input_text)
summary_tickers = ", ".join(preview_norm.accepted) if preview_norm.accepted else "未入力"
last_r = st.session_state.last_rule
expander_label = (
    f"⚙️ 銘柄・判定ルール設定（{summary_tickers}｜+{last_r.threshold_pct:.1f}%×{last_r.consecutive_days}日）"
)

with st.expander(expander_label, expanded=st.session_state.controls_expanded):
    # Quick preset buttons for effortless 1-tap testing on iPhone
    preset_c1, preset_c2, preset_c3 = st.columns(3)
    with preset_c1:
        if st.button("トヨタ単体", width="stretch", key="preset_toyota"):
            st.session_state.ticker_input_text = "7203"
            st.rerun()
    with preset_c2:
        if st.button("日本主力3銘柄", width="stretch", key="preset_jp"):
            st.session_state.ticker_input_text = "7203, 6758, 9984"
            st.rerun()
    with preset_c3:
        if st.button("日米ミックス5", width="stretch", key="preset_mix"):
            st.session_state.ticker_input_text = "7203, 6758, AAPL, NVDA, 7974"
            st.rerun()

    raw_tickers = st.text_area(
        "銘柄コード（最大5件・カンマまたは改行区切り）",
        key="ticker_input_text",
        height=76,
        help="4桁数字（例: 7203）は自動で .T を補完します。AAPL 等の米国株もそのまま入力できます。",
    )

    norm_res = parse_and_normalize_tickers(raw_tickers)

    if norm_res.overflow:
        excluded_str = ", ".join(norm_res.excluded)
        st.warning(f"最大5件までです（6件目以降は除外: {excluded_str}）")

    if norm_res.accepted:
        chips_html = "".join(f'<span class="ticker-chip">{t}</span>' for t in norm_res.accepted)
        st.markdown(f"<small>正規化後の対象ティッカー:</small><br>{chips_html}", unsafe_allow_html=True)
    else:
        st.info("銘柄コードを1件以上入力してください（例: 7203）")

    sl_c1, sl_c2 = st.columns(2)
    with sl_c1:
        threshold_pct = st.slider(
            "日次上昇率の閾値（%）",
            min_value=0.5,
            max_value=10.0,
            value=2.0,
            step=0.5,
            format="%.1f%%",
        )
    with sl_c2:
        consecutive_days = st.slider(
            "連続日数（日）",
            min_value=2,
            max_value=7,
            value=3,
            step=1,
            format="%d日",
        )

    force_refresh = st.checkbox(
        "キャッシュを無視して最新取得",
        value=False,
        help="通常は12時間の二重キャッシュを利用して429エラーを防ぎます。",
    )

    verify_clicked = st.button(
        "▶ 検証する",
        type="primary",
        width="stretch",
        disabled=(len(norm_res.accepted) == 0),
    )


# Execute on button click (or auto-run once on initial load for default 7203)
current_rule = RuleConfig(threshold_pct=threshold_pct, consecutive_days=consecutive_days)
if verify_clicked or (st.session_state.analyses is None and norm_res.accepted):
    if force_refresh and verify_clicked:
        st.session_state.refresh_nonce += 1
    nonce = st.session_state.refresh_nonce if force_refresh else 0
    analyses, bench_metas = run_verification(norm_res.accepted, current_rule, nonce)
    st.session_state.analyses = analyses
    st.session_state.bench_metas = bench_metas
    st.session_state.last_rule = current_rule
    # Collapse controls after verification so results appear immediately at top on iPhone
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
    st.info("上の設定パネルから銘柄コードを入力し、「▶ 検証する」を押してください。")
    st.stop()

st.caption(
    f"条件: 前日比 +{active_rule.threshold_pct:.1f}%以上 × {active_rule.consecutive_days}日連続 ｜ "
    f"判定アリ: **{len(hit_analyses)} / {len(valid_analyses)} 銘柄**"
)

# ---------------------------------------------------------------------------
# 1. Per-Ticker Summary Cards (Compact 2x2 KPI Grid — clean on iPhone & Desktop)
# ---------------------------------------------------------------------------
st.subheader("1. 銘柄別サマリー")
# Up to 3 columns on desktop; Streamlit automatically stacks cleanly to 1 column on iPhone
cols_per_row = min(len(analyses), 3)
for start_i in range(0, len(analyses), cols_per_row):
    row_items = analyses[start_i : start_i + cols_per_row]
    row_cols = st.columns(len(row_items))
    for col, a in zip(row_cols, row_items):
        with col:
            with st.container(border=True):
                if a.error:
                    st.markdown(f"**`{a.ticker}`**")
                    st.error(a.error)
                    continue

                badge_html = (
                    f'<span class="badge-hit">実績あり {a.hit_count}回</span>'
                    if a.hit
                    else '<span class="badge-miss">実績なし 0回</span>'
                )
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">'
                    f'<span style="font-weight:700;font-size:1.02rem;font-family:monospace;">{a.ticker}</span>'
                    f'{badge_html}'
                    f'</div>'
                    f'<div style="font-size:0.8rem;opacity:0.75;margin-top:2px;">{a.display_name}</div>'
                    f'<div class="kpi-grid-2">'
                    f'  <div class="kpi-box"><div class="kpi-label">最新終値</div><div class="kpi-val">{fmt_price(a.latest_close, a.currency_symbol)}</div></div>'
                    f'  <div class="kpi-box"><div class="kpi-label">20日平均出来高</div><div class="kpi-val">{fmt_vol(a.latest_20d_avg_volume)}</div></div>'
                    f'  <div class="kpi-box"><div class="kpi-label">平均出来高倍率</div><div class="kpi-val">{fmt_ratio(a.avg_volume_ratio)}</div></div>'
                    f'  <div class="kpi-box"><div class="kpi-label">対{a.primary_benchmark}超過</div><div class="kpi-val {val_color_class(a.avg_primary_excess_return_pct)}">{fmt_pct(a.avg_primary_excess_return_pct)}</div></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.caption(f"取得元: {a.fetch_meta.source}（{fmt_ttl(a.fetch_meta.ttl_remaining_sec)}）")


# ---------------------------------------------------------------------------
# 2. Forward Return Verification (+1d / +5d / +20d) — Mobile Card / Table Toggle
# ---------------------------------------------------------------------------
if valid_analyses:
    st.subheader("2. 達成後リターン検証")
    fwd_view = st.segmented_control(
        "表示形式",
        options=["カード（スマホ向け）", "一覧テーブル"],
        default="カード（スマホ向け）",
        label_visibility="collapsed",
        key="fwd_view_mode",
    )

    if fwd_view == "一覧テーブル":
        fwd_rows = []
        for a in valid_analyses:
            f1 = a.forward_stats[1]
            f5 = a.forward_stats[5]
            f20 = a.forward_stats[20]
            fwd_rows.append(
                {
                    "銘柄": a.ticker,
                    "達成": a.hit_count,
                    "+1d平均": round(f1.avg_return_pct, 2) if f1.avg_return_pct is not None else None,
                    "+1d勝率": round(f1.win_rate_pct, 1) if f1.win_rate_pct is not None else None,
                    "+5d平均": round(f5.avg_return_pct, 2) if f5.avg_return_pct is not None else None,
                    "+5d勝率": round(f5.win_rate_pct, 1) if f5.win_rate_pct is not None else None,
                    "+20d平均": round(f20.avg_return_pct, 2) if f20.avg_return_pct is not None else None,
                    "+20d勝率": round(f20.win_rate_pct, 1) if f20.win_rate_pct is not None else None,
                    "n (1/5/20d)": f"{f1.sample_count}/{f5.sample_count}/{f20.sample_count}",
                }
            )
        st.dataframe(
            pd.DataFrame(fwd_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "達成": st.column_config.NumberColumn(format="%d回"),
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
            with st.container(border=True):
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                    f'<strong><code>{a.ticker}</code> {a.display_name}</strong>'
                    f'<span style="font-size:0.78rem;opacity:0.75;">達成 {a.hit_count}回</span>'
                    f'</div>'
                    f'<div class="fwd-grid-3">'
                    f'  <div class="fwd-box">'
                    f'    <div class="fwd-horizon">+1営業日</div>'
                    f'    <div class="fwd-ret {val_color_class(f1.avg_return_pct)}">{fmt_pct(f1.avg_return_pct)}</div>'
                    f'    <div class="fwd-sub">勝率 {"—" if f1.win_rate_pct is None else f"{f1.win_rate_pct:.0f}%"} (n={f1.sample_count})</div>'
                    f'  </div>'
                    f'  <div class="fwd-box">'
                    f'    <div class="fwd-horizon">+5営業日</div>'
                    f'    <div class="fwd-ret {val_color_class(f5.avg_return_pct)}">{fmt_pct(f5.avg_return_pct)}</div>'
                    f'    <div class="fwd-sub">勝率 {"—" if f5.win_rate_pct is None else f"{f5.win_rate_pct:.0f}%"} (n={f5.sample_count})</div>'
                    f'  </div>'
                    f'  <div class="fwd-box">'
                    f'    <div class="fwd-horizon">+20営業日</div>'
                    f'    <div class="fwd-ret {val_color_class(f20.avg_return_pct)}">{fmt_pct(f20.avg_return_pct)}</div>'
                    f'    <div class="fwd-sub">勝率 {"—" if f20.win_rate_pct is None else f"{f20.win_rate_pct:.0f}%"} (n={f20.sample_count})</div>'
                    f'  </div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    st.caption(
        "※ 達成終了日基準。データ未確定の直近区間は除外し、有効サンプル数(n)を明記しています（勝率 = リターン > 0）。"
    )


# ---------------------------------------------------------------------------
# 3. Per-Ticker Tabs: Touch-Friendly Plotly Chart + Mobile Streak Cards / Table
# ---------------------------------------------------------------------------
if valid_analyses:
    st.subheader("3. チャート＆達成区間")
    tabs = st.tabs([f"{a.ticker} ({a.hit_count})" for a in valid_analyses])
    for tab, a in zip(tabs, valid_analyses):
        with tab:
            show_bench = st.toggle(
                f"主ベンチマーク（{a.primary_benchmark}）を重ね表示",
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
            st.caption(f"主ベンチマーク: `{a.primary_benchmark}` ／ 副比較: `{a.secondary_benchmark}`（点をタップで詳細表示）")

            if a.events:
                ev_view = st.segmented_control(
                    "区間表示",
                    options=["カード", "詳細テーブル"],
                    default="カード",
                    label_visibility="collapsed",
                    key=f"ev_view_{a.ticker}",
                )
                if ev_view == "詳細テーブル":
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
                            f'<div class="event-card">'
                            f'  <div class="event-head">'
                            f'    <span>#{ev.index} {ev.start_date} → {ev.end_date} ({ev.days}日)</span>'
                            f'    <span class="val-pos">{fmt_pct(ev.cum_return_pct)}</span>'
                            f'  </div>'
                            f'  <div class="event-meta">'
                            f'    <div>出来高倍率: <strong>{fmt_ratio(ev.volume_ratio)}</strong></div>'
                            f'    <div>前20日出来高: {fmt_vol(ev.pre_20d_avg_volume)}</div>'
                            f'    <div>対{ev.primary_benchmark}差: <strong class="{val_color_class(ev.primary_excess_return_pct)}">{fmt_pct(ev.primary_excess_return_pct)}</strong></div>'
                            f'    <div>対{ev.secondary_benchmark}差: <strong class="{val_color_class(ev.secondary_excess_return_pct)}">{fmt_pct(ev.secondary_excess_return_pct)}</strong></div>'
                            f'    <div style="grid-column:1 / -1;">達成後: +1d <b>{fmt_pct(ev.fwd_1d_pct)}</b> ／ +5d <b>{fmt_pct(ev.fwd_5d_pct)}</b> ／ +20d <b>{fmt_pct(ev.fwd_20d_pct)}</b></div>'
                            f'  </div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
            else:
                st.info(
                    f"{a.ticker} は直近1年間で条件（+{active_rule.threshold_pct:.1f}%×{active_rule.consecutive_days}日）を満たす区間がありませんでした。"
                )


# ---------------------------------------------------------------------------
# 4. Earnings Month & Recent IR Summary (Hit Tickers Only)
# ---------------------------------------------------------------------------
st.subheader("4. 決算月・直近IR要約（判定アリ限定）")
if not hit_analyses:
    st.info("判定アリとなった銘柄がないため、決算月・直近IR要約は対象外です。")
else:
    st.caption(f"判定アリ対象: {len(hit_analyses)}銘柄（実績なし・エラー銘柄は除外）")
    for a in hit_analyses:
        ir = a.ir_summary
        fiscal_label = ir.fiscal_month if ir else "未取得"
        with st.expander(
            f"{a.ticker}（{a.display_name}）｜{fiscal_label}",
            expanded=(len(hit_analyses) == 1),
        ):
            st.markdown(
                f'<span class="badge-hit">判定アリ {a.hit_count}回</span> '
                f'<span class="badge-fiscal">決算月: {fiscal_label}</span>',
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
                    src_part = f"（{item.source}）" if item.source else ""
                    st.markdown(f"- **`{item.date}`** {title_md} {src_part}")
                    st.caption(item.summary)
                st.caption(f"IRキャッシュ: {ir.cache_source}（公開記事の事実要約のみ・推測補完なし）")


# ---------------------------------------------------------------------------
# 5. Bottom Mobile-Friendly Download Bar (No sidebar needed on iPhone!)
# ---------------------------------------------------------------------------
st.divider()
st.subheader("5. 検証結果のダウンロード")
ts_label = datetime.now().strftime("%Y%m%d_%H%M")
dl_c1, dl_c2 = st.columns(2)
with dl_c1:
    st.download_button(
        label="⬇ JSON 出力",
        data=export_to_json_bytes(analyses, active_rule),
        file_name=f"streak_analysis_{ts_label}.json",
        mime="application/json",
        width="stretch",
        key="dl_json_main",
    )
with dl_c2:
    st.download_button(
        label="⬇ CSV (BOM付)",
        data=export_to_csv_bom_bytes(analyses),
        file_name=f"streak_analysis_{ts_label}.csv",
        mime="text/csv",
        width="stretch",
        key="dl_csv_main",
    )
