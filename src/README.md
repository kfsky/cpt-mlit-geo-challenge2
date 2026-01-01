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

## 目的変数の面積正規化

### 前処理（pipeline.py）

目的変数の生成時に、設定に応じて面積正規化を行う。`target` が `money_room` かつ `target_normalize_by` が `house_area` の場合にのみ有効化される。

実装: `compute_train_y()`（`src/pipeline.py`）

```python
def compute_train_y(train: pl.DataFrame, cfg: DictConfig) -> pl.Series:
    """目的変数を計算（オプションで面積正規化）"""
    if cfg.target == "money_room" and cfg.get("target_normalize_by") == "house_area":
        return (train["money_room"] / train["house_area"]).log1p()
    return train[cfg.target].log1p()
```

### 後処理（postprocess.py）

推論値を `expm1` で戻した後、面積正規化が有効な場合は `house_area` を掛け戻す。

実装: `PostProcessor.transform()`（`src/postprocess.py`）

```python
# expm1で元のスケールに戻す
preds_original = np.expm1(preds)

# 面積正規化の逆変換（house_areaを掛け戻す）
if self.cfg.target == "money_room" and self.cfg.get("target_normalize_by") == "house_area":
    house_area = test_df["house_area"].cast(pl.Float64).to_numpy()
    preds_original = preds_original * house_area
```

その後の置換ロジック（フルマッチ置換など）は従来どおり `preds_original` に対して適用される。

### データフロー（正規化有効時）

```
inputs/train.csv + 補助データ
         ↓
    Preprocessor（前処理）
         ↓
    目的変数生成: y = log1p(money_room / house_area)
         ↓
    特徴量ブロック変換
         ↓
    Runner（CV + 学習 + OOF予測）
         ↓
    PostProcessor（後処理）
      - expm1(pred)
      - pred *= house_area（正規化解除）
      - 置換ロジック/クリップ適用
         ↓
    output/{exp_name}/submission/*.csv（元スケールのmoney_room）
```

### 設定例

```yaml
# config/exp011.yaml（抜粋）
exp_name: exp011
target: money_room
target_normalize_by: house_area
```

### 補足

- 正規化は `money_room` に限定。`target` を変更する場合は正規化は自動的に無効になる
- `house_area` は推論時の逆変換にも使用するため、学習/推論双方で整合した型・前処理が必要である（実装では `Float64` にキャストし丸めを適宜実施）
