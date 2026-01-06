import os

import hydra
from dotenv import load_dotenv
import numpy as np
import polars as pl
import wandb
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import mean_absolute_percentage_error
from loguru import logger

from src.core.utils import (
    result_plot, to_feature, seed_everything, make_gkf,
    scatter_plot, reduce_memory_usage_pl, Serializer
)
from src.models.model_lgbm import MyLGBMModel
from src.models.model_cb import MyCatRegressor
from src.postprocess import PostProcessor
from src.preprocess import Preprocessor
from src.runner import exp_env
from src.runner.runner import Runner

load_dotenv()


def make_target(train: pl.DataFrame, cfg: DictConfig) -> pl.Series:
    """目的変数（log1p済み）を返す"""
    if cfg.target == "money_room" and cfg.get("target_normalize_by") == "house_area":
        return (train["money_room"] / train["house_area"]).log1p()
    return train[cfg.target].log1p()


def build_outlier_mask(y: pl.Series, cfg: DictConfig) -> pl.Series:
    """外れ値判定（目的変数計算後）"""
    if cfg.target == "money_room" and cfg.get("target_normalize_by") == "house_area":
        # log1p(money_room / house_area) <= 8 を除外
        return y > 8.0
    # それ以外は全件有効
    return pl.Series([True] * y.len())


def compute_target_and_mask(
    train: pl.DataFrame, cfg: DictConfig
) -> tuple[pl.Series, pl.Series]:
    """目的変数と外れ値マスクを返す"""
    y = make_target(train, cfg)
    valid_mask = build_outlier_mask(y, cfg)
    return y, valid_mask


def build_process_blocks(cfg, whole_df):
    """YAMLからprocess_blocksを動的に生成"""
    blocks = []

    for block_cfg in cfg.features.blocks:
        columns = block_cfg.get("columns", [])
        # columnsを除外した設定を作成
        block_cfg_without_columns = {k: v for k, v in block_cfg.items() if k != "columns"}

        if columns:
            # columnsがある場合は各カラムに対してブロックを生成
            for col in columns:
                block_or_partial = instantiate(block_cfg_without_columns, column=col)

                if callable(block_or_partial) and not hasattr(block_or_partial, "transform"):
                    block = block_or_partial(whole_df=whole_df)
                else:
                    block = block_or_partial

                blocks.append(block)
        else:
            # columnsがない場合は単一ブロックを生成
            block_or_partial = instantiate(block_cfg_without_columns)

            if callable(block_or_partial) and not hasattr(block_or_partial, "transform"):
                block = block_or_partial(whole_df=whole_df)
            else:
                block = block_or_partial

            blocks.append(block)

    return blocks


# create submission
def create_submission(preds, cfg, is_postprocessed=False):
    sample_sub = pl.read_csv(
        os.path.join(cfg.paths.input, "sample_submit.csv"),
        has_header=False,
        new_columns=["id", cfg.target]
    )
    if is_postprocessed:
        # 後処理済みの場合はそのまま使用
        post_preds = [0 if x < 0 else x for x in preds]
    else:
        # predsはlog1p変換済みなのでexpm1で戻す
        preds_original = np.expm1(preds)
        post_preds = [0 if x < 0 else x for x in preds_original]
    sample_sub = sample_sub.with_columns(pl.Series(cfg.target, post_preds))
    sample_sub.write_csv(os.path.join(cfg.paths.submission, f'{cfg.exp_name}.csv'), include_header=False)


@hydra.main(version_base=None, config_path="../config", config_name="config")
def main(cfg: DictConfig):
    # set seed
    seed_everything(cfg.seed)
    _cwd = hydra.utils.get_original_cwd()

    wandb_api_key = os.environ.get("WANDB_API_KEY")
    if wandb_api_key is None:
        raise ValueError("WANDB_API_KEY environment variable not set")
    else:
        wandb.login(key=wandb_api_key)

    # 環境セットアップ
    exp_env.make_env(cfg)

    train_df = pl.read_csv(cfg.train_csv, infer_schema_length=100000)
    train_df = train_df.with_columns(
        pl.col("target_ym").cast(pl.String).str.slice(0, 4).cast(pl.Int32).alias("year"),
        pl.col("land_youto").cast(pl.String)
    )
    test_df = pl.read_csv(cfg.test_csv, infer_schema_length=100000)
    test_df = test_df.with_columns(
        pl.col("target_ym").cast(pl.String).str.slice(0, 4).cast(pl.Int32).alias("year"),
        pl.col("land_youto").cast(pl.String)
    )
    test_len = test_df.height

    # 国土数値情報を結合
    train_chika_df = pl.read_csv(cfg.chika_train_csv)
    test_chika_df = pl.read_csv(cfg.chika_test_csv)

    # 公地価データの読み込み
    train_area_hist_df = pl.read_csv(cfg.chika_hist_train_csv)
    train_area_hist_df = train_area_hist_df.unique(subset=["full_address", "land_youto", "year"])
    test_area_hist_df = pl.read_csv(cfg.chika_hist_test_csv)
    test_area_hist_df = test_area_hist_df.unique(subset=["full_address", "land_youto", "year"])

    # 駅乗降客数の読み込み
    train_station_user_df = pl.read_csv(cfg.station_user_train_csv, infer_schema_length=100000)
    train_station_user_df = train_station_user_df.drop(
        ["full_address","rosen_name1", "eki_name1", "rosen_name2", "eki_name2"]
    )
    test_station_user_df = pl.read_csv(cfg.station_user_test_csv, infer_schema_length=100000)
    test_station_user_df = test_station_user_df.drop(
        ["full_address","rosen_name1", "eki_name1", "rosen_name2", "eki_name2"]
    )

    # concat
    train_df = pl.concat([train_df, train_chika_df[['area_value']]], how="horizontal")
    test_df = pl.concat([test_df, test_chika_df[['area_value']]], how="horizontal")
    train_df = pl.concat([train_df, train_station_user_df], how="horizontal")
    test_df = pl.concat([test_df, test_station_user_df], how="horizontal")

    # 結合用にyearカラムを作成
    train_df = train_df.with_columns(
        pl.col("target_ym").cast(pl.String).str.slice(0, 4).cast(pl.Int64).alias("year")
    )
    test_df = test_df.with_columns(
        pl.col("target_ym").cast(pl.String).str.slice(0, 4).cast(pl.Int64).alias("year")
    )

    # merge
    train_df = train_df.join(train_area_hist_df, on=["full_address", "year", "land_youto"], how="left")
    test_df = test_df.join(test_area_hist_df, on=["full_address", "year", "land_youto"], how="left")

    # --- area_value欠損補完（land_youto不一致の場合はNoDataの値で埋める） ---
    feat_cols = ["area_value_latest", "area_value_1y_ago", "area_value_2y_ago", "area_value_3y_ago"]

    # NoData参照テーブル作成
    train_area_nodata = (
        train_area_hist_df
        .filter(pl.col("land_youto") == "NoData")
        .select(["year", "full_address"] + feat_cols)
        .group_by(["year", "full_address"])
        .agg([pl.col(c).mean() for c in feat_cols])
    )
    test_area_nodata = (
        test_area_hist_df
        .filter(pl.col("land_youto") == "NoData")
        .select(["year", "full_address"] + feat_cols)
        .group_by(["year", "full_address"])
        .agg([pl.col(c).mean() for c in feat_cols])
    )

    # NoData値を横付け
    train_df = train_df.join(
        train_area_nodata.rename({c: f"{c}_nodata" for c in feat_cols}),
        on=["year", "full_address"],
        how="left"
    )
    test_df = test_df.join(
        test_area_nodata.rename({c: f"{c}_nodata" for c in feat_cols}),
        on=["year", "full_address"],
        how="left"
    )

    # 欠損補完
    need_fill_expr = pl.all_horizontal([pl.col(c).is_null() for c in feat_cols])
    for c in feat_cols:
        train_df = train_df.with_columns(
            pl.when(need_fill_expr).then(pl.col(f"{c}_nodata")).otherwise(pl.col(c)).alias(c)
        )
        test_df = test_df.with_columns(
            pl.when(need_fill_expr).then(pl.col(f"{c}_nodata")).otherwise(pl.col(c)).alias(c)
        )

    # 作業列削除
    nodata_cols = [f"{c}_nodata" for c in feat_cols]
    train_df = train_df.drop(nodata_cols)
    test_df = test_df.drop(nodata_cols)
    # --- area_value欠損補完 ここまで ---

    assert test_df.height == test_len

    # 前処理・異常値処理
    preprocessor = Preprocessor(cfg)
    train = preprocessor.transform(train_df, is_train=True)
    test = preprocessor.transform(test_df, is_train=False)

    # trainとtestで型が異なるカラムをtrainの型に揃える
    common_cols = set(train.columns) & set(test.columns)
    for col in common_cols:
        if train.schema[col] != test.schema[col]:
            test = test.with_columns(pl.col(col).cast(train.schema[col]))

    whole_df = pl.concat([train, test], how="diagonal")

    process_blocks = build_process_blocks(cfg, whole_df)

    # 目的変数と外れ値マスクを計算
    train_y, valid_mask = compute_target_and_mask(train, cfg)

    # 外れ値除去
    removed_count = int((~valid_mask).sum())
    if removed_count > 0:
        logger.info(f"Removed {removed_count} rows by target normalization outlier rule (log1p(price_per_area) <= 8)")
        train = train.filter(valid_mask)
        train_y = train_y.filter(valid_mask)

    # create train_x, test_x
    train_x = to_feature(train, process_blocks, is_train=True)
    test_x = to_feature(test, process_blocks)

    # メモリ使用量削減
    train_x = reduce_memory_usage_pl(train_x, "train_x")
    test_x = reduce_memory_usage_pl(test_x, "test_x")

    logger.info(f"train_y shape: {train_y.shape}")
    logger.info(f"train_x shape: {train_x.shape}")
    logger.info(f"test_x shape: {test_x.shape}")

    # 元のtrain行数を記録（pseudo-label用）
    n_original_train = train_x.height

    # Pseudo-label処理
    pseudo_cfg = cfg.get("pseudo_label", None)
    if pseudo_cfg is not None and pseudo_cfg.get("enabled", False):
        logger.info("=== Pseudo-label enabled ===")
        pseudo_pred_path = pseudo_cfg.pred_path
        pseudo_pred = Serializer.load(pseudo_pred_path)
        pseudo_pred = np.asarray(pseudo_pred)
        logger.info(f"Loaded pseudo predictions from {pseudo_pred_path}")
        logger.info(f"  shape: {pseudo_pred.shape}, mean={pseudo_pred.mean():.4f}")

        # test_xの型をtrain_xに揃える（reduce_memory_usageで異なる型になっている可能性があるため）
        for col in test_x.columns:
            if train_x.schema[col] != test_x.schema[col]:
                test_x = test_x.with_columns(pl.col(col).cast(train_x.schema[col]))

        # test_xをtrain_xに追加
        train_x = pl.concat([train_x, test_x], how="vertical")

        # pseudo targetを作成（exp016のpredをtargetとして使用）
        pseudo_y = pl.Series(pseudo_pred)
        train_y = pl.concat([train_y, pseudo_y])

        # pseudo行用のダミーbuilding_id（ユニークな文字列）
        pseudo_building_ids = pl.Series(
            [f"pseudo_{i}" for i in range(test_x.height)]
        )
        train_building_id = pl.concat([train["building_id"], pseudo_building_ids])

        # pseudo行用のダミーhouse_area（後処理用）
        train_house_area = pl.concat([train["house_area"], test["house_area"]])

        logger.info(f"After pseudo-label: train_x shape: {train_x.shape}")
        logger.info(f"After pseudo-label: train_y shape: {train_y.shape}")
    else:
        train_building_id = train["building_id"]
        train_house_area = train["house_area"]

    # set model based on config (detect by parameter keys)
    if "iterations" in cfg.model:
        model = MyCatRegressor
    else:
        model = MyLGBMModel

    # set run params (from config)
    run_params = {
        "metrics": mean_absolute_percentage_error,
        "cv": make_gkf,
        "groups": train_building_id,
        "feature_select_method": cfg.run.feature_select_method,
        "feature_select_fold": cfg.run.feature_select_fold,
        "feature_select_num": cfg.run.feature_select_num,
        "folds": cfg.run.folds,
        "seeds": list(cfg.run.seeds),
        "n_original_train": n_original_train,  # pseudo-label用
    }

    # set model params (from config)
    model_params = OmegaConf.to_container(cfg.model, resolve=True)

    # fit params (from config)
    fit_params = OmegaConf.to_container(cfg.run.fit, resolve=True)

    # features
    features = {
        "train_x": train_x,
        "test_x": test_x,
        "train_y": train_y,
        "house_area_train": train_house_area,
    }

    # run model
    runner = Runner(cfg=cfg,
                    run_params=run_params,
                    model_params=model_params,
                    fit_params=fit_params,
                    model=model,
                    features=features,
                    use_wandb=True
                    )
    runner.run_train_cv()
    runner.run_predict_cv()

    # 後処理
    postprocessor = PostProcessor(cfg, train_df)
    final_preds = postprocessor.transform(test_df, runner.preds)

    # make_submission
    create_submission(preds=final_preds, cfg=cfg, is_postprocessed=True)

    # plot result
    # pseudo-label使用時は元のtrain_yのみでプロット
    if runner.n_original_train is not None and runner.n_original_train < len(train_y):
        train_y_plot = train_y[:runner.n_original_train]
    else:
        train_y_plot = train_y
    result_plot(train_y=train_y_plot, oof=runner.oof, cfg=cfg)
    scatter_plot(train_y=train_y_plot, oof=runner.oof, cfg=cfg)


if __name__ == "__main__":
    main()
