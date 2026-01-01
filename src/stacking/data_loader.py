import os
from typing import List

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
    exp_names: List[str], base_path: str, run_name: str
) -> pl.DataFrame:
    """
    複数実験のテスト予測をロードして横結合する。

    Args:
        exp_names: 実験名のリスト
        base_path: 出力ベースパス
        run_name: ランサフィックス

    Returns:
        DataFrame: 各実験の予測カラムを持つDataFrame
    """
    logger.info("Loading test predictions...")
    pred_dfs = []
    for exp_name in exp_names:
        pred_path = os.path.join(base_path, exp_name, "preds", f"preds{run_name}.pkl")
        logger.info(f"Loading predictions from: {pred_path}")
        preds = Serializer.load(pred_path)
        logger.info(
            f"  -> {exp_name}: mean={preds.mean():.4f}, std={preds.std():.4f}, "
            f"min={preds.min():.4f}, max={preds.max():.4f}"
        )
        pred_df = pl.DataFrame({f"pred_{exp_name}": preds})
        pred_dfs.append(pred_df)

    return pl.concat(pred_dfs, how="horizontal")
