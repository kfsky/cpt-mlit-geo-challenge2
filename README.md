# 第2回 国土交通省 地理空間情報データチャレンジ

国土交通省が整備するオープンデータ「国土数値情報」と民間企業のデータを活用し、不動産の売買価格の予測モデルを構築するコンペティション。

## コンペ概要

- **開催期間**: 2025年11月14日 ～ 2026年1月9日 23:59
- **主催**: 国土交通省 地理空間情報課
- **全体統括**: 一般社団法人不動産建設データ活用推進協会 GIS・人流データ委員会
- **プラットフォーム**: 株式会社SIGNATE

## スケジュール

- 2025.11.14（金）: コンペティション開始
- 2025.12.15（月）23:59: チーム結成期限
- 2026.01.09（金）23:59: コンペティション終了
- 2026.01.14（水）: 入賞者決定（予定）
- 2026.01.28（水）: 表彰式（東京ビッグサイト G空間EXPO2026）

## 提供データ

| 名称 | 内容 | 提供元 |
|------|------|--------|
| 国土数値情報 | 全国の地理空間情報を含むGISデータ | 国土交通省 |
| 登記所備付地図データ | 不動産登記に関連する地図や図面の電子データ | 法務省 |
| 物件データ | 2019年～2023年の1月、7月の全国の中古マンションと中古戸建の売買価格と物件情報 | 株式会社LIFULL |

## How to use

```bash
uv sync --all-extras
```

### 実験実行

```bash
# デフォルト設定で実行
python src/pipeline.py

# 特定の実験設定で実行
python src/pipeline.py --config-name exp011
```

## 目的変数の面積正規化

`money_room` を `house_area` で割った値を学習ターゲットとして扱い、`log1p` 変換する。推論後は `expm1` で戻したうえで、`house_area` を掛け戻して元スケールの `money_room` に復元する。

### 設定項目

| 設定キー | 値 | 説明 |
|---------|-----|------|
| `target_normalize_by` | `null` | 正規化なし（デフォルト） |
| `target_normalize_by` | `house_area` | 面積で割って正規化 |

### サンプル設定

```yaml
# config/config.yaml（デフォルト）
target: money_room
target_normalize_by: null

# config/exp011.yaml（面積正規化有効）
target: money_room
target_normalize_by: house_area
```

### 実行例

```bash
# 専用の実験設定を使う（推奨）
python src/pipeline.py --config-name exp011

# 既存の実験設定に上書きして有効化
python src/pipeline.py --config-name exp004 target_normalize_by=house_area exp_name=exp004_norm

# 無効化（上書きでオフにする）
python src/pipeline.py --config-name exp011 target_normalize_by=null exp_name=exp011_no_norm
```

### 注意点

- `house_area` が欠損している行は前処理の対象外になる可能性がある
- 提出CSVは常に元スケール（正規化解除後）の `money_room` が出力される
