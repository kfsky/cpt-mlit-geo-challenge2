import os

import numpy as np
import polars as pl
from loguru import logger
from omegaconf import DictConfig


def create_submission(
    preds: np.ndarray, cfg: DictConfig, is_postprocessed: bool = False
) -> None:
    """
    提出CSVファイルを作成する。

    Args:
        preds: 予測値配列
        cfg: 設定
        is_postprocessed: 後処理済みかどうか
    """
    sample_sub = pl.read_csv(
        os.path.join(cfg.paths.input, "sample_submit.csv"),
        has_header=False,
        new_columns=["id", cfg.target],
    )
    if is_postprocessed:
        post_preds = [0 if x < 0 else x for x in preds]
    else:
        preds_original = np.expm1(preds)
        post_preds = [0 if x < 0 else x for x in preds_original]
    sample_sub = sample_sub.with_columns(pl.Series(cfg.target, post_preds))
    submission_path = os.path.join(cfg.paths.submission, f"{cfg.exp_name}.csv")
    sample_sub.write_csv(submission_path, include_header=False)
    logger.info(f"Submission saved to: {submission_path}")
