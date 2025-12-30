import polars as pl
import numpy as np
from omegaconf import DictConfig


class PostProcessor:
    """予測値の後処理を行うクラス"""

    def __init__(self, cfg: DictConfig, train_df: pl.DataFrame):
        self.cfg = cfg
        self.train_df = train_df
        self._build_lookup_tables()

    def _build_lookup_tables(self):
        """訓練データからunit_code, bukken_idのルックアップテーブルを作成"""
        # unit_code = unit_id + "_" + unit_name
        df = self.train_df.with_columns(
            (pl.col("unit_id").cast(pl.String) + "_" + pl.col("unit_name").cast(pl.String))
            .alias("unit_code")
        )

        # unit_codeごとの実績値（最新または平均）
        self.uni_lookup = (
            df.group_by("unit_code")
            .agg(pl.col("money_room").mean().alias("uni_money_room"))
        )

        # bukken_idごとの実績値
        self.buk_lookup = (
            df.group_by("bukken_id")
            .agg(pl.col("money_room").mean().alias("buk_money_room"))
        )

        # Full Match: (building_id, room_floor, unit_area)ごとの実績値
        self.full_match_lookup = (
            self.train_df.group_by(["building_id", "room_floor", "unit_area"])
            .agg(pl.col("money_room").mean().alias("full_match_money_room"))
        )

    def transform(self, test_df: pl.DataFrame, preds: np.ndarray) -> np.ndarray:
        """後処理を適用"""
        # expm1で元のスケールに戻す
        preds_original = np.expm1(preds)

        # test_dfにunit_codeを追加
        test_with_code = test_df.with_columns(
            (pl.col("unit_id").cast(pl.String) + "_" + pl.col("unit_name").cast(pl.String))
            .alias("unit_code")
        )

        # predカラムを追加
        test_with_pred = test_with_code.with_columns(
            pl.Series("pred", preds_original)
        )

        # Full Match: (building_id, room_floor, unit_area)でjoinして置き換え
        test_with_pred = test_with_pred.join(
            self.full_match_lookup,
            on=["building_id", "room_floor", "unit_area"],
            how="left"
        )
        test_with_pred = test_with_pred.with_columns(
            pl.when(pl.col("full_match_money_room").is_not_null())
            .then(pl.col("full_match_money_room"))
            .otherwise(pl.col("pred"))
            .alias("pred")
        )

        # # unit_codeでjoinして置き換え
        # test_with_pred = test_with_pred.join(self.uni_lookup, on="unit_code", how="left")
        # test_with_pred = test_with_pred.with_columns(
        #     pl.when(pl.col("uni_money_room").is_not_null())
        #     .then(pl.col("uni_money_room"))
        #     .otherwise(pl.col("pred"))
        #     .alias("pred")
        # )

        # # bukken_idでjoinして置き換え
        # test_with_pred = test_with_pred.join(self.buk_lookup, on="bukken_id", how="left")
        # test_with_pred = test_with_pred.with_columns(
        #     pl.when(pl.col("buk_money_room").is_not_null())
        #     .then(pl.col("buk_money_room"))
        #     .otherwise(pl.col("pred"))
        #     .alias("pred")
        # )

        # 負の値を0に
        final_preds = test_with_pred["pred"].to_numpy()
        final_preds = np.maximum(final_preds, 0)

        return final_preds
