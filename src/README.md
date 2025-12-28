# src ディレクトリ

実験パイプラインのソースコード。

## ディレクトリ構成

```
src/
├── core/                  # 基盤モジュール
│   ├── base_model.py     # モデルの抽象基底クラス
│   ├── base_feature.py   # 特徴量ブロックの基底クラス
│   └── utils.py          # ユーティリティ（シード設定、CV分割等）
├── features/              # 特徴量エンジニアリング
│   └── features_blocks.py # 各種特徴量変換ブロック
├── models/                # モデル実装
│   ├── model_lgbm.py     # LightGBM
│   ├── model_xgb.py      # XGBoost
│   ├── model_cb.py       # CatBoost
│   ├── model_mlp.py      # MLP (PyTorch)
│   └── model_ridge.py    # Ridge Regression
├── runner/                # 実験実行エンジン
│   ├── runner.py         # CV・学習・予測実行
│   └── exp_env.py        # 実験環境セットアップ
├── pipeline.py            # メインエントリポイント
├── preprocess.py          # データ前処理
├── postprocess.py         # 予測値後処理
└── interpolate.py         # 補間処理
```

## 各モジュールの役割

### core/

モデルと特徴量ブロックの基底クラス、共通ユーティリティを提供。

### features/

Hydra設定から動的に生成される特徴量変換ブロック群。
主なブロック: ContinuousBlock, CountEncodingBlock, LabelEncodingBlock, AggregationBlock, ArithmeticCrossBlock 等

### models/

各種機械学習モデルの実装。base_model.py を継承し、fit/predict/save_model インターフェースを統一。

### runner/

クロスバリデーション、OOF予測、W&B ロギング、特徴量選択を担当。

### pipeline.py

データ読み込み → 前処理 → 特徴量生成 → 学習・予測 → 後処理 → 提出ファイル生成の一連の流れを実行。

## 実行コマンド

### 環境構築

```bash
uv sync --all-extras
```

### 実験実行

```bash
# デフォルト設定で実行
python src/pipeline.py

# 特定の実験設定で実行
python src/pipeline.py --config-name exp004

# パラメータ上書き
python src/pipeline.py --config-name exp004 run.folds=3
```

### 利用可能な実験設定

- exp002, exp003, exp004, exp005

## データフロー

```
inputs/train.csv + 補助データ
         ↓
    Preprocessor（前処理）
         ↓
    特徴量ブロック変換
         ↓
    Runner（CV + 学習 + OOF予測）
         ↓
    PostProcessor（後処理）
         ↓
    output/{exp_name}/submission/*.csv
```

## 設定ファイルとの関係

config/ ディレクトリの YAML ファイルと連携:

- `config/model/*.yaml` → モデルパラメータ
- `config/features/*.yaml` → 特徴量ブロック定義
- `config/run/*.yaml` → CV・学習パラメータ
- `config/paths/*.yaml` → 入出力パス
