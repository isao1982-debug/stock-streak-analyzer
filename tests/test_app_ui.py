from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.models import FetchMeta, IRItem, IRSummary

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _mock_df(n_days: int = 80, rally: bool = True) -> pd.DataFrame:
    dates = pd.bdate_range(end="2026-12-23", periods=n_days)
    closes = [2500.0]
    vols = [20_000_000.0]
    for i in range(1, n_days):
        if rally and i in (30, 31, 32):
            closes.append(closes[-1] * 1.03)
            vols.append(40_000_000.0)
        else:
            closes.append(closes[-1] * 1.001)
            vols.append(20_000_000.0)
    return pd.DataFrame(
        {"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": vols},
        index=dates,
    )


def test_streamlit_app_mobile_optimized_renders_and_enforces_5_limit():
    def fake_fetch(ticker, **kwargs):
        if ticker == "9999.T":
            return None, FetchMeta(ticker=ticker, source="error"), "9999.T: データ取得失敗"
        return _mock_df(rally=(ticker != "7974.T")), FetchMeta(ticker=ticker, source="disk_cache", ttl_remaining_sec=36000), None

    def fake_ir(ticker, **kwargs):
        return IRSummary(
            ticker=ticker,
            fiscal_month="3月決算",
            items=[IRItem(date="2026-11-06", title="決算短信", summary="営業利益が堅調に推移")],
            available=True,
            message="",
            cache_source="disk_cache",
        )

    with (
        patch("src.fetcher.fetch_price_history", side_effect=fake_fetch),
        patch("src.fetcher.fetch_ticker_display_name", side_effect=lambda ticker, **kw: f"Name-{ticker}"),
        patch("src.ir_fetcher.fetch_ir_summary", side_effect=fake_ir),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=20)
        at.run()
        assert not at.exception

        # Enter 6 tickers in the mobile-friendly top control panel -> triggers overflow warning
        at.text_area[0].set_value("7203, 6758, AAPL, 7974, 9999, NVDA").run()
        assert not at.exception
        assert any("最大5件までです" in w.value for w in at.warning)

        # Click the primary verify button ("▶ 検証する")
        verify_btn = [b for b in at.button if "検証する" in b.label][0]
        verify_btn.click().run()
        assert not at.exception

        # Should display error card for 9999.T while keeping valid tickers analyzed
        assert any("9999.T" in e.value for e in at.error)
        # Should have JSON and CSV download buttons both in main area and sidebar
        assert len(at.get("download_button")) >= 2
