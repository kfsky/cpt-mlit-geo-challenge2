import os

import hydra
import numpy as np
import polars as pl
from loguru import logger
from omegaconf import DictConfig

from src.core.utils import result_plot, scatter_plot, seed_everything
from src.postprocess import PostProcessor
from src.preprocess import Preprocessor
from src.runner import exp_env
from src.stacking import (
    compute_alignment_mask,
    create_submission,
    load_oof_predictions_aligned,
    load_test_predictions,
    stratified_stacking,
)


@hydra.main(version_base=None, config_path="../config", config_name="stacking/exp001")
def main(cfg: DictConfig):
    seed_everything(cfg.seed)
    _cwd = hydra.utils.get_original_cwd()

    # 環境セットアップ
    exp_env.make_env(cfg)

    logger.info(f"Stacking experiment: {cfg.exp_name}")
    logger.info(f"Base experiments: {cfg.base_experiments}")

    # グループカラムの取得（nullの場合はNone）
    group_column = cfg.get("group_column", None)
    logger.info(f"Group column: {group_column if group_column else 'None (global model)'}")

    # 訓練・テストデータをロード
    train_df = pl.read_csv(cfg.train_csv, infer_schema_length=100000)
    test_df = pl.read_csv(cfg.test_csv, infer_schema_length=100000)

    # アラインメントマスクを計算（前処理前の生データから）
    alignment_mask = compute_alignment_mask(train_df)
    logger.info(
        f"Alignment mask: {int(alignment_mask.sum())}/{len(alignment_mask)} records kept"
    )

    # 前処理（pipeline.pyと同じ処理）
    preprocessor = Preprocessor(cfg)
    train = preprocessor.transform(train_df, is_train=True)
    test = preprocessor.transform(test_df, is_train=False)

    logger.info(f"Train samples after preprocessing: {train.height}")

    # 目的変数をロード
    train_y = train[cfg.target].log1p()

    # ベース実験からOOF・予測をロード
    base_output_path = os.path.join(_cwd, "output")
    run_name = f"_{cfg.target}"

    # 外部実験の設定を取得（生データと同じレコード数を持つ実験）
    external_experiments = set(cfg.get("external_experiments", []))
    if external_experiments:
        logger.info(f"External experiments (will be aligned): {external_experiments}")

    # log1p変換が必要な実験の設定を取得（予測値が元の価格スケールの場合）
    require_log1p_experiments = set(cfg.get("require_log1p_experiments", []))
    if require_log1p_experiments:
        logger.info(f"Require log1p experiments: {require_log1p_experiments}")

    train_stacked = load_oof_predictions_aligned(
        exp_names=list(cfg.base_experiments),
        base_path=base_output_path,
        run_name=run_name,
        alignment_mask=alignment_mask,
        external_experiments=external_experiments,
    )
    test_stacked = load_test_predictions(
        exp_names=list(cfg.base_experiments),
        base_path=base_output_path,
        run_name=run_name,
        require_log1p_experiments=require_log1p_experiments,
    )

    logger.info(f"Stacked features shape (train): {train_stacked.shape}")
    logger.info(f"Stacked features shape (test): {test_stacked.shape}")

    # ベースモデル間の相関係数を計算
    train_stacked_np = train_stacked.to_numpy()
    exp_names = list(cfg.base_experiments)
    if len(exp_names) > 1:
        corr_matrix = np.corrcoef(train_stacked_np.T)
        logger.info("Base model correlations:")
        for i in range(len(exp_names)):
            for j in range(i + 1, len(exp_names)):
                logger.info(f"  {exp_names[i]} vs {exp_names[j]}: {corr_matrix[i, j]:.4f}")

    # グループカラムを取得（前処理後のデータから）
    if group_column:
        train_groups = train[group_column]
        test_groups = test[group_column]
    else:
        raise ValueError("group_column is required for stratified stacking")

    # Stratified Stacking（層化スタッキング）
    oof_preds, test_preds = stratified_stacking(
        train_stacked=train_stacked_np,
        test_stacked=test_stacked.to_numpy(),
        train_y=train_y,
        train_groups=train_groups,
        test_groups=test_groups,
        cv_groups=train["building_id"],
        alpha=cfg.get("stratified_alpha", 10.0),
        r2_threshold=cfg.get("stratified_r2_threshold", 0.5),
        min_group_size=cfg.get("min_group_size", 10),
        use_cv=cfg.get("use_cv", True),
    )

    # 後処理前の予測値統計
    logger.info(
        f"Before postprocess: mean={test_preds.mean():.4f}, std={test_preds.std():.4f}, "
        f"min={test_preds.min():.4f}, max={test_preds.max():.4f}"
    )

    # 後処理
    postprocessor = PostProcessor(cfg, train)
    preds_postprocessed = postprocessor.transform(test, test_preds)

    # 後処理後の予測値統計
    logger.info(
        f"After postprocess: mean={preds_postprocessed.mean():.4f}, "
        f"std={preds_postprocessed.std():.4f}, "
        f"min={preds_postprocessed.min():.4f}, max={preds_postprocessed.max():.4f}"
    )

    # 提出ファイル作成
    create_submission(preds=preds_postprocessed, cfg=cfg, is_postprocessed=True)

    # プロット生成
    result_plot(train_y=train_y, oof=oof_preds, cfg=cfg)
    scatter_plot(train_y=train_y, oof=oof_preds, cfg=cfg)

    logger.info(f"Stacking complete! Submission saved to {cfg.paths.submission}")


if __name__ == "__main__":
    main()
