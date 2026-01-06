import os
from typing import List, Optional, Set

import numpy as np
import pandas as pd
import polars as pl
from loguru import logger

from src.core.utils import Serializer


def load_oof_predictions(
    exp_names: List[str], base_path: str, run_name: str
) -> pl.DataFrame:
    """
    複数実験のOOF予測をロードして横結合する。

    Args:
        exp_names: 実験名のリスト (e.g., ["exp003", "exp004", "exp005"])
        base_path: 出力ベースパス
        run_name: ランサフィックス (e.g., "_money_room")

    Returns:
        DataFrame: 各実験のOOFカラムを持つDataFrame
    """
    logger.info("Loading OOF predictions...")
    oof_dfs = []
    for exp_name in exp_names:
        oof_path = os.path.join(base_path, exp_name, "preds", f"oof{run_name}.pkl")
        logger.info(f"Loading OOF from: {oof_path}")
        oof = Serializer.load(oof_path)
        logger.info(
            f"  -> {exp_name}: mean={oof.mean():.4f}, std={oof.std():.4f}, "
            f"min={oof.min():.4f}, max={oof.max():.4f}"
        )
        oof_df = pl.DataFrame({f"oof_{exp_name}": oof})
        oof_dfs.append(oof_df)

    return pl.concat(oof_dfs, how="horizontal")


def load_test_predictions(
    exp_names: List[str],
    base_path: str,
    run_name: str,
    require_log1p_experiments: Optional[Set[str]] = None,
) -> pl.DataFrame:
    """
    複数実験のテスト予測をロードして横結合する。

    Args:
        exp_names: 実験名のリスト
        base_path: 出力ベースパス
        run_name: ランサフィックス
        require_log1p_experiments: log1p変換が必要な実験名のセット
                                   （予測値が元の価格スケールの場合）

    Returns:
        DataFrame: 各実験の予測カラムを持つDataFrame
    """
    require_log1p_experiments = require_log1p_experiments or set()

    logger.info("Loading test predictions...")
    pred_dfs = []
    for exp_name in exp_names:
        pred_path = os.path.join(base_path, exp_name, "preds", f"preds{run_name}.pkl")
        logger.info(f"Loading predictions from: {pred_path}")
        preds = Serializer.load(pred_path)

        # DataFrameの場合はNumPy arrayに変換
        if isinstance(preds, pd.DataFrame):
            col_name = preds.columns[0]
            logger.info(f"  -> Converting DataFrame to array (column: {col_name})")
            preds = preds[col_name].values

        # log1p変換が必要な実験の場合は変換を適用
        if exp_name in require_log1p_experiments:
            logger.info(f"  -> {exp_name}: applying log1p transformation")
            preds = np.log1p(preds)

        logger.info(
            f"  -> {exp_name}: mean={preds.mean():.4f}, std={preds.std():.4f}, "
            f"min={preds.min():.4f}, max={preds.max():.4f}"
        )
        pred_df = pl.DataFrame({f"pred_{exp_name}": preds})
        pred_dfs.append(pred_df)

    return pl.concat(pred_dfs, how="horizontal")


def compute_alignment_mask(raw_train: pl.DataFrame) -> pl.Series:
    """
    生データから前処理フィルタリングマスクを計算する。

    preprocess.pyの_remove_outliersと同じ条件を適用する。

    Args:
        raw_train: 生の訓練データ（inputs/train.csv）

    Returns:
        Boolean Series（True = 保持するレコード）
    """
    return raw_train["house_area"] >= 10


def load_oof_predictions_aligned(
    exp_names: List[str],
    base_path: str,
    run_name: str,
    alignment_mask: pl.Series,
    external_experiments: Optional[Set[str]] = None,
) -> pl.DataFrame:
    """
    複数実験のOOF予測をロードし、必要に応じてアラインメントを適用して横結合する。

    external_experimentsに含まれる実験は、生データ（inputs/train.csv）と同じ
    レコード数を持っていると仮定し、alignment_maskを適用してフィルタリングする。

    Args:
        exp_names: 実験名のリスト
        base_path: 出力ベースパス
        run_name: ランサフィックス（例: "_money_room"）
        alignment_mask: compute_alignment_mask()で計算したマスク
        external_experiments: 生データと同じレコード数を持つ実験名のセット
                              （例: {"aratake_best"}）

    Returns:
        DataFrame: 各実験のOOFカラムを持つDataFrame（全て同じレコード数）
    """
    external_experiments = external_experiments or set()
    expected_length = int(alignment_mask.sum())
    raw_length = len(alignment_mask)

    logger.info(
        f"Loading OOF predictions with alignment "
        f"(raw: {raw_length}, expected: {expected_length})..."
    )
    oof_dfs = []

    for exp_name in exp_names:
        oof_path = os.path.join(base_path, exp_name, "preds", f"oof{run_name}.pkl")
        logger.info(f"Loading OOF from: {oof_path}")
        oof = Serializer.load(oof_path)

        # DataFrameの場合はNumPy arrayに変換
        if isinstance(oof, pd.DataFrame):
            # 最初のカラムを使用（通常は'proba'など）
            col_name = oof.columns[0]
            logger.info(f"  -> Converting DataFrame to array (column: {col_name})")
            oof = oof[col_name].values

        # 外部実験の場合はアラインメントマスクを適用
        if exp_name in external_experiments:
            if len(oof) != raw_length:
                raise ValueError(
                    f"OOF length mismatch for external experiment {exp_name}: "
                    f"got {len(oof)}, expected raw length {raw_length}"
                )
            mask_np = alignment_mask.to_numpy()
            oof = oof[mask_np]
            logger.info(
                f"  -> {exp_name}: aligned from {raw_length} to {len(oof)} records"
            )

        # 長さの検証
        if len(oof) != expected_length:
            raise ValueError(
                f"OOF length mismatch for {exp_name}: "
                f"got {len(oof)}, expected {expected_length}"
            )

        logger.info(
            f"  -> {exp_name}: mean={oof.mean():.4f}, std={oof.std():.4f}, "
            f"min={oof.min():.4f}, max={oof.max():.4f}"
        )
        oof_df = pl.DataFrame({f"oof_{exp_name}": oof})
        oof_dfs.append(oof_df)

    return pl.concat(oof_dfs, how="horizontal")
