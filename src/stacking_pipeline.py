import os

import hydra
import polars as pl
from loguru import logger
from omegaconf import DictConfig

from src.core.utils import result_plot, scatter_plot, seed_everything
from src.preprocess import Preprocessor
from src.runner import exp_env
from src.stacking import (
    GroupedStackingRunner,
    create_submission,
    load_oof_predictions,
    load_test_predictions,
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

    train_stacked = load_oof_predictions(
        list(cfg.base_experiments), base_output_path, run_name
    )
    test_stacked = load_test_predictions(
        list(cfg.base_experiments), base_output_path, run_name
    )

    logger.info(f"Stacked features shape (train): {train_stacked.shape}")
    logger.info(f"Stacked features shape (test): {test_stacked.shape}")

    # グループカラムを取得（前処理後のデータから）
    if group_column:
        train_groups = train[group_column]
        test_groups = test[group_column]
    else:
        train_groups = None
        test_groups = None

    # スタッキングを実行
    runner = GroupedStackingRunner(cfg)
    runner.run_train_cv(train_stacked, train_y, train_groups)
    runner.run_predict(test_stacked, test_groups)

    # 提出ファイル作成
    create_submission(preds=runner.preds, cfg=cfg, is_postprocessed=False)

    # プロット生成
    result_plot(train_y=train_y, oof=runner.oof, cfg=cfg)
    scatter_plot(train_y=train_y, oof=runner.oof, cfg=cfg)

    logger.info(f"Stacking complete! Submission saved to {cfg.paths.submission}")


if __name__ == "__main__":
    main()
