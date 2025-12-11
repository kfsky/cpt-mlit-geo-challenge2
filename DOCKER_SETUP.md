# Docker環境セットアップガイド

このプロジェクトでGPU対応のDocker環境を使用するためのガイドです。

## 前提条件

### 必要なソフトウェア
- Docker Engine 20.10.0以上
- Docker Compose 2.0以上
- NVIDIA Container Toolkit

### NVIDIA Container Toolkitのインストール

#### Ubuntu/Debian
```bash
# GPGキーの追加
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

# リポジトリの追加
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# パッケージの更新とインストール
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# Dockerの再起動
sudo systemctl restart docker
```

## 使用方法

### 1. 基本的な使用方法

#### コンテナのビルドと起動
```bash
# コンテナをビルド
docker-compose build

# 開発環境の起動
docker-compose up -d ml-env

# コンテナに入る
docker-compose exec ml-env bash
```

#### GPU動作確認
```bash
# コンテナ内でGPUを確認
./check_gpu.sh

# または個別に確認
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```

### 2. Jupyter Notebook使用

#### Jupyter Labの起動
```bash
# Jupyter専用コンテナを起動
docker-compose up -d jupyter

# ブラウザで http://localhost:8889 にアクセス
```

#### 手動でJupyter起動
```bash
# 開発環境コンテナに入る
docker-compose exec ml-env bash

# Jupyter Labを起動
uv run jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --NotebookApp.token='' --NotebookApp.password=''
```

### 3. 依存関係の管理

#### パッケージの追加
```bash
# コンテナ内で新しいパッケージを追加
uv add package-name

# 開発用パッケージの追加
uv add --dev package-name

# 依存関係の同期
uv sync --all-extras
```

#### 変更の永続化
```bash
# コンテナを再ビルド（依存関係が変わった場合）
docker-compose build ml-env
```

### 4. 実行例

#### Pythonスクリプトの実行
```bash
# コンテナ内でスクリプトを実行
docker-compose exec ml-env uv run python src/your_script.py

# または
docker-compose exec ml-env bash
uv run python src/your_script.py
```

#### テストの実行
```bash
# テストを実行
docker-compose exec ml-env uv run pytest tests/
```

## トラブルシューティング

### GPU関連の問題

#### GPUが認識されない場合
```bash
# ホストでGPUを確認
nvidia-smi

# NVIDIA Container Toolkitの設定確認
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

#### CUDA関連エラー
```bash
# CUDAバージョンの確認
nvidia-smi

# コンテナ内でCUDAバージョンを確認
docker-compose exec ml-env nvcc --version
```

### メモリ関連の問題

#### メモリ不足エラー
```bash
# Dockerのメモリ制限を確認・調整
docker system df
docker system prune

# 共有メモリの増加（必要に応じてdocker-compose.ymlに追加）
# shm_size: '8gb'
```

## ファイル構成

```
.
├── Dockerfile              # メインのDockerfile
├── docker-compose.yml      # Docker Compose設定
├── DOCKER_SETUP.md         # このファイル
├── pyproject.toml          # Python依存関係
├── uv.lock                 # ロックファイル
└── ...
```

## 注意事項

1. **GPU対応**: NVIDIA GPUとCUDA 11.8対応のドライバが必要
2. **メモリ**: 機械学習モデルによっては大量のメモリが必要
3. **セキュリティ**: 本番環境では適切なセキュリティ設定を行う
4. **データ永続化**: 重要なデータは適切にボリュームマウントする

## 参考資料

- [Docker公式ドキュメント](https://docs.docker.com/)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- [PyTorch Docker Images](https://hub.docker.com/r/pytorch/pytorch)