# 連続上昇ブレイクアウト検証ツール（Stock Streak Analyzer）

銘柄コードを入力すると、直近1年間の過去チャート（日足・調整後終値）を検証し、**「前日比 +2.0%以上が3日連続」**（閾値・日数はスライダー変更可）した実績・出来高倍率・達成後フォワードリターン・市場指数超過リターン・判定アリ銘柄の決算月＆直近IR要約を一括表示する Streamlit Web アプリです。

## 主な機能（パターンA：サイドバー＆タブ統合型）

- **銘柄入力・正規化（最大5件）**: カンマ／改行区切り入力、前後空白除去・大文字化、4桁数字（例: `7203`）への `.T` 自動補完。6件以上入力時は先頭5件のみ対象とし警告表示。
- **ルール調整スライダー**: 日次上昇率 `0.5%〜10.0%`（0.5%刻み・初期値 `2.0%`）、連続日数 `2〜7日`（1日刻み・初期値 `3日`）。
- **429エラー対策＆二重キャッシュ**:
  1. Streamlit `@st.cache_data(ttl=43200)` による12時間メモリキャッシュ
  2. `.cache_yfinance/` への CSV ディスクキャッシュ（TTL 12時間）
  3. 銘柄ごとの順次取得（`threads=False`）＋リクエスト間待機＋429時指数バックオフ付きリトライ（最大4回）
  4. リトライ全滅時は期限切れディスクキャッシュを自動フォールバック利用
- **分析指標**:
  - 達成回数・開始日〜終了日・累積リターン（開始前日終値比）・開始前日20日平均出来高
  - 出来高倍率（区間平均出来高 ÷ 開始前日20日平均出来高、ゼロ除算防止・欠損時 `None`）
  - 達成後フォワードリターン検証（`+1d` / `+5d` / `+20d` の平均リターン・勝率・有効サンプル数）
  - 市場指数相対比較（日本株 `.T` → 日経平均 `^N225`、米国株等 → S&P 500 `^GSPC` を主ベンチマークとし、両方との比較値を保持）
- **決算月・直近IR要約（判定アリ銘柄限定）**: 決算月（取得不可時は「未取得」）と公開ソースから取得した直近IR/ニュースの事実ベース要約を表示。
- **エクスポート**: 全銘柄の検証結果を **JSON** および **CSV（UTF-8 BOM付）** でダウンロード可能。

---

## セットアップ＆起動方法

```bash
# 1. 仮想環境の作成と有効化（macOS / Linux）
python3 -m venv .venv
source .venv/bin/activate

# （Windows PowerShell の場合）
# python -m venv .venv
# .venv\Scripts\Activate.ps1

# 2. 依存パッケージのインストール
pip install -r requirements.txt

# 3. アプリ起動
streamlit run app.py
```

ブラウザが自動で開かない場合は、ターミナルに表示される `http://localhost:8501` にアクセスしてください。

### テスト実行

```bash
pip install -r requirements-dev.txt
pytest -v
```

---

## Streamlit Community Cloud へのデプロイ手順（GitHub連携・iPhoneから利用可能）

GitHub リポジトリと連携すると、無料・HTTPS対応のURLが発行され、iPhoneのSafari等からいつでも利用できます。

### ステップ1: GitHub にリポジトリを作成
1. [GitHub](https://github.com/new) で新しいリポジトリを作成します（例: `stock-streak-analyzer`）。
   - ※ Public / Private どちらでも Streamlit Community Cloud にデプロイ可能です（無料枠は Private リポジトリも1アプリまで対応）。

### ステップ2: ローカルのコードを GitHub へ push
```bash
git init -b main
git add .
git commit -m "Initial commit: Stock Streak Analyzer (Pattern A)"
git remote add origin https://github.com/<あなたのユーザー名>/stock-streak-analyzer.git
git push -u origin main
```
> `.gitignore` により `.venv/` と `.cache_yfinance/` は自動で除外されます。

### ステップ3: Streamlit Community Cloud でデプロイ
1. [Streamlit Community Cloud](https://share.streamlit.io/) に GitHub アカウントでサインインします。
2. 右上の **「Create app」→「Deploy a public app from GitHub」**（Private の場合はリポジトリ権限を許可）を選択します。
3. 以下を設定して **「Deploy」** を押します。
   - **Repository**: `<あなたのユーザー名>/stock-streak-analyzer`
   - **Branch**: `main`
   - **Main file path**: `app.py`
   - **Advanced settings → Python version**: `3.12`（推奨・依存パッケージのビルドが安定します）
4. 1〜2分ほどでビルドが完了し、`https://<アプリ名>.streamlit.app` が発行されます。このURLを iPhone の Safari で開いて「ホーム画面に追加」するとアプリのように使えます。

### クラウド運用時の補足
- Streamlit Community Cloud のコンテナ再起動時はディスクキャッシュ（`.cache_yfinance/`）が初期化されますが、次回アクセス時に自動で再構築され、稼働中はメモリキャッシュ（12h）＋ディスクキャッシュ（12h）の両方が機能します。
- 本アプリは API キー不要（Secrets 設定不要）で動作します。

---

## ディレクトリ構成

```text
stock-streak-analyzer/
├── app.py                 # Streamlit UI エントリーポイント（パターンA）
├── requirements.txt       # 必要パッケージ一覧
├── README.md              # セットアップ・制限事項ドキュメント
├── .streamlit/
│   └── config.toml        # テーマ・UI設定
├── src/
│   ├── models.py          # データモデル定義
│   ├── normalizer.py      # 銘柄正規化・5件上限チェック
│   ├── fetcher.py         # yfinance順次取得・CSVキャッシュ・429バックオフ
│   ├── analyzer.py        # 連続上昇判定・出来高倍率・フォワード・指数比較
│   ├── ir_fetcher.py      # 判定アリ銘柄向け 決算月・直近IR収集
│   └── exporter.py        # JSON / UTF-8 BOM付CSV 出力
└── tests/
    └── test_core.py       # ロジック・キャッシュ・エクスポート単体テスト
```

---

## 制限事項・注意点

### 1. 連続達成区間の定義
- 指定した閾値（例: `+2.0%`）を連続して満たした**極大連続区間（例: 4日連続なら1区間・4日間）**を1回の達成としてカウントします（重複カウントを防ぎ、出来高倍率・フォワードリターンを明確化するため）。
- 開始前日時点で20営業日分の出来高データが揃っていない区間（1年チャート冒頭20営業日以内）では、20日平均出来高および出来高倍率は欠損（`None` / `—`）となります。

### 2. 決算月・直近IR取得の制限
- 決算月は `yfinance` の `info`（`lastFiscalYearEnd` / `nextFiscalYearEnd`）および `income_stmt` から推定取得します。Yahoo Finance 側でメタデータが提供されていない銘柄では `未取得` と表示されます。
- 直近IR情報は `yfinance` ニュースおよび公開RSS（Google News RSS）から自動収集し、元記事の見出し・説明文をそのまま短縮表示します（AIによる推測や内容の捏造は行いません）。適時開示（TDnet等）の全件網羅は保証されないため、重要な投資判断には必ず各社の公式IRページをご確認ください。
- ネットワーク制限やレート制限等で取得できない場合は「IR情報を自動取得できませんでした（公式IRページを確認してください）」と明示します。

### 3. 市場指数比較の制限
- 日本株（`.T`）と米国株（`^GSPC` 等）では祝祭日・休場日が異なるため、ベンチマーク指数の終値は個別銘柄の営業日カレンダーに合わせて直前営業日値で前方補完（forward-fill）して同期間リターンを算出しています。
- 過去1年のデータおよび比較指標は情報提供・検証目的であり、特定の投資行動を推奨するものではありません。
