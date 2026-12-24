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
    page_title="連続上昇ブレイクアウト検証ツール",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle modern CSS polish (respects both Streamlit light & dark themes)
st.markdown(
    """
    <style>
    .ticker-chip {
        display: inline-block;
        padding: 2px 8px;
        margin: 2px 4px 2px 0;
        border-radius: 6px;
        font-size: 0.8rem;
        font-family: monospace;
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
        border: 1px solid rgba(16, 185, 129, 0.4);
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
    }
    .badge-fiscal {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(37, 99, 235, 0.14);
        color: #2563eb;
        border: 1px solid rgba(37, 99, 235, 0.35);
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
            fillcolor="rgba(16, 185, 129, 0.16)",
            line_width=0,
            layer="below",
        )

    # Stock Close line
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=closes,
            mode="lines",
            name=f"{analysis.ticker} 調整後終値",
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
                name=f"{analysis.primary_benchmark} (始点基準換算)",
                line=dict(color="#f59e0b", width=1.6, dash="dot"),
                hovertemplate="<b>%{x}</b><br>指数換算: %{y:,.2f}<extra></extra>",
            )
        )

    # Streak End-Date Markers
    if analysis.events:
        marker_dates = [ev.end_date for ev in analysis.events]
        marker_prices = [records[ev.end_pos]["close"] for ev in analysis.events]
        marker_texts = [f"#{ev.index} ({fmt_pct(ev.cum_return_pct)})" for ev in analysis.events]
        marker_custom = [
            f"期間: {ev.start_date} → {ev.end_date} ({ev.days}日)<br>"
            f"累積リターン: {fmt_pct(ev.cum_return_pct)}<br>"
            f"出来高倍率: {fmt_ratio(ev.volume_ratio)}<br>"
            f"対{ev.primary_benchmark}差: {fmt_pct(ev.primary_excess_return_pct)}"
            for ev in analysis.events
        ]
        fig.add_trace(
            go.Scatter(
                x=marker_dates,
                y=marker_prices,
                mode="markers+text",
                name="達成最終日",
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

    fig.update_layout(
        height=340,
        margin=dict(l=16, r=16, t=28, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(showgrid=False, title=None),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(128,128,128,0.18)",
            title="調整後終値",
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
            text=f"{ticker} の直近1年データを検証中 ({step + 1}/{total_steps})...",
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
# Pattern A: Left Sidebar (Inputs, Rule Sliders, Verify Button, Cache & Export)
# ---------------------------------------------------------------------------
if "refresh_nonce" not in st.session_state:
    st.session_state.refresh_nonce = 0
if "analyses" not in st.session_state:
    st.session_state.analyses = None
if "bench_metas" not in st.session_state:
    st.session_state.bench_metas = {}
if "last_rule" not in st.session_state:
    st.session_state.last_rule = RuleConfig()

with st.sidebar:
    st.markdown("### 銘柄・判定ルール設定")

    raw_tickers = st.text_area(
        "銘柄コード入力（最大5件・改行またはカンマ区切り）",
        value="7203",
        height=110,
        help="例: 7203, 6758, AAPL（4桁数字は自動で .T を補完します）",
    )

    norm_res = parse_and_normalize_tickers(raw_tickers)

    if norm_res.overflow:
        excluded_str = ", ".join(norm_res.excluded)
        st.warning(f"最大5件までです（6件目以降は除外: {excluded_str}）")

    if norm_res.accepted:
        st.caption("正規化後の対象ティッカー:")
        chips_html = "".join(f'<span class="ticker-chip">{t}</span>' for t in norm_res.accepted)
        st.markdown(chips_html, unsafe_allow_html=True)
    else:
        st.info("銘柄コードを1件以上入力してください（例: 7203）")

    st.divider()

    threshold_pct = st.slider(
        "日次上昇率の閾値（%）",
        min_value=0.5,
        max_value=10.0,
        value=2.0,
        step=0.5,
        format="%.1f%%",
    )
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
        help="通常は12時間の二重キャッシュ（メモリ＋CSVディスク）を利用して429エラーを防ぎます。",
    )

    verify_clicked = st.button(
        "▶ 検証する",
        type="primary",
        width="stretch",
        disabled=(len(norm_res.accepted) == 0),
    )

    st.divider()

    # Cache & 429 protection info card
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

    # Export buttons in sidebar (Pattern A layout)
    if st.session_state.analyses:
        st.divider()
        st.markdown("**検証結果エクスポート**")
        rule_for_export = st.session_state.last_rule
        ts_label = datetime.now().strftime("%Y%m%d_%H%M")
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                label="⬇ JSON",
                data=export_to_json_bytes(st.session_state.analyses, rule_for_export),
                file_name=f"streak_analysis_{ts_label}.json",
                mime="application/json",
                width="stretch",
            )
        with col_dl2:
            st.download_button(
                label="⬇ CSV (BOM)",
                data=export_to_csv_bom_bytes(st.session_state.analyses),
                file_name=f"streak_analysis_{ts_label}.csv",
                mime="text/csv",
                width="stretch",
            )


# Execute on button click (or auto-run once on initial launch with default 7203)
current_rule = RuleConfig(threshold_pct=threshold_pct, consecutive_days=consecutive_days)
if verify_clicked or (st.session_state.analyses is None and norm_res.accepted):
    if force_refresh and verify_clicked:
        st.session_state.refresh_nonce += 1
    nonce = st.session_state.refresh_nonce if force_refresh else 0
    analyses, bench_metas = run_verification(norm_res.accepted, current_rule, nonce)
    st.session_state.analyses = analyses
    st.session_state.bench_metas = bench_metas
    st.session_state.last_rule = current_rule
    st.rerun()


# ---------------------------------------------------------------------------
# Pattern A: Main Area
# ---------------------------------------------------------------------------
analyses: list[TickerAnalysis] = st.session_state.analyses or []
active_rule: RuleConfig = st.session_state.last_rule
valid_analyses = [a for a in analyses if a.error is None]
hit_analyses = [a for a in valid_analyses if a.hit]

hdr_left, hdr_right = st.columns([3, 1])
with hdr_left:
    st.title("📈 連続上昇ブレイクアウト検証ツール")
    st.caption(
        f"直近1年間の日足調整後終値から「前日比 +{active_rule.threshold_pct:.1f}%以上が"
        f"{active_rule.consecutive_days}日連続」した実績・出来高倍率・フォワードリターン・市場指数比較を検証"
    )
with hdr_right:
    if analyses:
        st.metric(
            label="判定アリ銘柄",
            value=f"{len(hit_analyses)} / {len(valid_analyses)} 銘柄",
            border=True,
        )

if not analyses:
    st.info("左のサイドバーから銘柄コードを入力し、「▶ 検証する」を押してください。")
    st.stop()

# ---------------------------------------------------------------------------
# 1. Per-Ticker Summary Cards
# ---------------------------------------------------------------------------
st.subheader("1. 銘柄別サマリー")
card_cols = st.columns(min(len(analyses), 5))
for col, a in zip(card_cols, analyses):
    with col:
        with st.container(border=True):
            if a.error:
                st.markdown(f"**`{a.ticker}`**")
                st.error(a.error)
                continue

            badge_html = (
                '<span class="badge-hit">実績あり</span>'
                if a.hit
                else '<span class="badge-miss">実績なし</span>'
            )
            st.markdown(f"**`{a.ticker}`** {badge_html}", unsafe_allow_html=True)
            st.caption(a.display_name)
            st.metric("達成回数", f"{a.hit_count} 回")

            st.markdown(
                f"""
                - **最新終値**: {fmt_price(a.latest_close, a.currency_symbol)}
                - **20日平均出来高**: {fmt_vol(a.latest_20d_avg_volume)}
                - **平均出来高倍率**: {fmt_ratio(a.avg_volume_ratio)}
                - **対{a.primary_benchmark}超過**: {fmt_pct(a.avg_primary_excess_return_pct)}
                """
            )
            st.caption(f"取得元: {a.fetch_meta.source} ({fmt_ttl(a.fetch_meta.ttl_remaining_sec)})")


# ---------------------------------------------------------------------------
# 2. Forward Return Verification Table (+1d / +5d / +20d)
# ---------------------------------------------------------------------------
if valid_analyses:
    st.subheader("2. 達成後リターン検証（フォワードリターン）")
    fwd_rows = []
    for a in valid_analyses:
        f1 = a.forward_stats[1]
        f5 = a.forward_stats[5]
        f20 = a.forward_stats[20]
        fwd_rows.append(
            {
                "銘柄": a.ticker,
                "銘柄名": a.display_name,
                "達成回数": a.hit_count,
                "+1d 平均(%)": round(f1.avg_return_pct, 2) if f1.avg_return_pct is not None else None,
                "+1d 勝率(%)": round(f1.win_rate_pct, 1) if f1.win_rate_pct is not None else None,
                "+5d 平均(%)": round(f5.avg_return_pct, 2) if f5.avg_return_pct is not None else None,
                "+5d 勝率(%)": round(f5.win_rate_pct, 1) if f5.win_rate_pct is not None else None,
                "+20d 平均(%)": round(f20.avg_return_pct, 2) if f20.avg_return_pct is not None else None,
                "+20d 勝率(%)": round(f20.win_rate_pct, 1) if f20.win_rate_pct is not None else None,
                "有効サンプル数 (1d/5d/20d)": f"{f1.sample_count} / {f5.sample_count} / {f20.sample_count}",
            }
        )

    fwd_df = pd.DataFrame(fwd_rows)
    st.dataframe(
        fwd_df,
        width="stretch",
        hide_index=True,
        column_config={
            "達成回数": st.column_config.NumberColumn(format="%d回"),
            "+1d 平均(%)": st.column_config.NumberColumn(format="%.2f%%"),
            "+1d 勝率(%)": st.column_config.NumberColumn(format="%.1f%%"),
            "+5d 平均(%)": st.column_config.NumberColumn(format="%.2f%%"),
            "+5d 勝率(%)": st.column_config.NumberColumn(format="%.1f%%"),
            "+20d 平均(%)": st.column_config.NumberColumn(format="%.2f%%"),
            "+20d 勝率(%)": st.column_config.NumberColumn(format="%.1f%%"),
        },
    )
    st.caption(
        "※ 達成終了日（end_pos）を基準に翌営業日(+1d)・5営業日後(+5d)・20営業日後(+20d)を算出。"
        "データ未確定の直近区間は除外し、有効サンプル数(n)を右端に明記しています。勝率 = リターン > 0 の割合。"
    )


# ---------------------------------------------------------------------------
# 3. Per-Ticker Tabs: Interactive Closing Chart + Streak Intervals Table
# ---------------------------------------------------------------------------
if valid_analyses:
    st.subheader("3. 終値チャート＆達成区間一覧（銘柄別タブ）")
    tabs = st.tabs([f"{a.ticker} ({a.hit_count}回)" for a in valid_analyses])
    for tab, a in zip(tabs, valid_analyses):
        with tab:
            top_c1, top_c2 = st.columns([3, 1])
            with top_c1:
                st.markdown(
                    f"**{a.ticker} — {a.display_name}**  "
                    f"（主ベンチマーク: `{a.primary_benchmark}` / 副比較: `{a.secondary_benchmark}`）"
                )
            with top_c2:
                show_bench = st.checkbox(
                    f"{a.primary_benchmark} を重ね表示",
                    value=True,
                    key=f"bench_toggle_{a.ticker}",
                )

            fig = build_price_chart(a, show_benchmark=show_bench)
            st.plotly_chart(fig, width="stretch")

            if a.events:
                ev_rows = []
                for ev in a.events:
                    ev_rows.append(
                        {
                            "#": ev.index,
                            "開始日": ev.start_date,
                            "終了日": ev.end_date,
                            "連続日数": ev.days,
                            "累積リターン(%)": round(ev.cum_return_pct, 2),
                            "開始前日20日平均出来高": round(ev.pre_20d_avg_volume, 0)
                            if ev.pre_20d_avg_volume is not None
                            else None,
                            "出来高倍率": round(ev.volume_ratio, 2)
                            if ev.volume_ratio is not None
                            else None,
                            f"対{ev.primary_benchmark}差(%)": round(ev.primary_excess_return_pct, 2)
                            if ev.primary_excess_return_pct is not None
                            else None,
                            f"対{ev.secondary_benchmark}差(%)": round(ev.secondary_excess_return_pct, 2)
                            if ev.secondary_excess_return_pct is not None
                            else None,
                            "+1d(%)": round(ev.fwd_1d_pct, 2) if ev.fwd_1d_pct is not None else None,
                            "+5d(%)": round(ev.fwd_5d_pct, 2) if ev.fwd_5d_pct is not None else None,
                            "+20d(%)": round(ev.fwd_20d_pct, 2) if ev.fwd_20d_pct is not None else None,
                        }
                    )
                st.dataframe(
                    pd.DataFrame(ev_rows),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "連続日数": st.column_config.NumberColumn(format="%d日"),
                        "累積リターン(%)": st.column_config.NumberColumn(format="%.2f%%"),
                        "開始前日20日平均出来高": st.column_config.NumberColumn(format="%,.0f"),
                        "出来高倍率": st.column_config.NumberColumn(format="%.2fx"),
                        f"対{a.primary_benchmark}差(%)": st.column_config.NumberColumn(format="%.2f%%"),
                        f"対{a.secondary_benchmark}差(%)": st.column_config.NumberColumn(format="%.2f%%"),
                        "+1d(%)": st.column_config.NumberColumn(format="%.2f%%"),
                        "+5d(%)": st.column_config.NumberColumn(format="%.2f%%"),
                        "+20d(%)": st.column_config.NumberColumn(format="%.2f%%"),
                    },
                )
            else:
                st.info(
                    f"{a.ticker} は直近1年間で「前日比 +{active_rule.threshold_pct:.1f}%以上 × "
                    f"{active_rule.consecutive_days}日連続」を満たす区間がありませんでした。"
                )


# ---------------------------------------------------------------------------
# 4. Earnings Month & Recent IR Summary (Hit Tickers Only)
# ---------------------------------------------------------------------------
st.subheader("4. 決算月・直近IR要約（判定アリ銘柄のみ）")
if not hit_analyses:
    st.info("判定アリとなった銘柄がないため、決算月・直近IR要約は表示対象外です。")
else:
    st.caption(f"判定アリ対象: {len(hit_analyses)}銘柄（実績なし・取得エラー銘柄は除外しています）")
    for a in hit_analyses:
        ir = a.ir_summary
        fiscal_label = ir.fiscal_month if ir else "未取得"
        with st.expander(
            f"{a.ticker} ({a.display_name}) ｜ 達成 {a.hit_count}回 ｜ 決算月: {fiscal_label}",
            expanded=True,
        ):
            st.markdown(
                f'<span class="badge-hit">判定アリ ({a.hit_count}回)</span> '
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
                    st.caption(f"  {item.summary}")
                st.caption(f"IRキャッシュ: {ir.cache_source}（公開情報からの事実要約のみ表示・推測補完なし）")
