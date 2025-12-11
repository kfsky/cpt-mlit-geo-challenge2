# GPU対応のPyTorchベースイメージを使用
FROM pytorch/pytorch:2.0.1-cuda11.8-cudnn8-devel

# 作業ディレクトリを設定
WORKDIR /app

# システムパッケージの更新とuvのインストール
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        git \
        curl \
        build-essential \
        && rm -rf /var/lib/apt/lists/*

# UV (Python package manager) のインストール
RUN pip install uv

# pyproject.tomlとuv.lockをコピー
COPY pyproject.toml uv.lock ./

# 依存関係の事前インストール（キャッシュ効率化）
RUN uv sync --all-extras

# プロジェクトファイルをコピー
COPY . .

# 開発用のポート設定（Jupyter用）
EXPOSE 8888

# GPUの動作確認スクリプト
RUN echo '#!/bin/bash\n\
echo "=== GPU確認 ==="\n\
nvidia-smi\n\
echo ""\n\
echo "=== PyTorch GPU確認 ==="\n\
python -c "import torch; print(f\"CUDA available: {torch.cuda.is_available()}\"); print(f\"CUDA version: {torch.version.cuda}\"); print(f\"Device count: {torch.cuda.device_count()}\")"' > /app/check_gpu.sh && \
    chmod +x /app/check_gpu.sh

# デフォルトコマンド
CMD ["bash"]