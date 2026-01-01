import polars as pl
import numpy as np
from omegaconf import DictConfig
from loguru import logger


class PostProcessor:
    """予測値の後処理を行うクラス"""

    def __init__(self, cfg: DictConfig, train_df: pl.DataFrame):
        self.cfg = cfg
        self.train_df = train_df
        self._build_lookup_tables()

    def _make_building_key(self, df: pl.DataFrame) -> pl.DataFrame:
        """building_key を生成（住所 + 構造 + 築年）

        - 住所: 空白除去の簡易正規化
        - 構造: null は空文字
        - 築年: year_built を使用（null は -1）
        """
        return (
            df.with_columns(
                pl.col("full_address").cast(pl.Utf8).fill_null("").str.replace_all(r"\s+", "").alias("addr_norm"),
                pl.col("building_structure").cast(pl.Utf8).fill_null("").alias("struct"),
                pl.col("year_built").cast(pl.Int64).fill_null(-1).alias("year_built_i64"),
            )
            .with_columns(
                pl.concat_str(
                    [
                        pl.col("addr_norm"),
                        pl.col("struct"),
                        pl.col("year_built_i64").cast(pl.Utf8),
                    ],
                    separator="_",
                ).alias("building_key")
            )
            .drop(["addr_norm", "struct", "year_built_i64"])
        )

    def _build_lookup_tables(self):
        """訓練データから各種ルックアップテーブルを作成"""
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

        # Full Match: (building_key, floor_count, house_area, unit_id) ごとの実績値
        # - dtype を統一: floor_count -> Int64, house_area -> Float64 丸め, unit_id -> Int64
        # - train側でmoney_roomが同一値の場合のみマッチ対象とする（複数レコードでも値が同じならOK）
        train_with_key = self._make_building_key(self.train_df)
        full_match_all = (
            train_with_key.select(
                "building_key",
                pl.col("floor_count").cast(pl.Int64).alias("floor_count"),
                pl.col("house_area").cast(pl.Float64).round(2).alias("house_area"),
                pl.col("unit_id").cast(pl.Int64).alias("unit_id"),
                pl.col("money_room"),
            )
            .group_by(["building_key", "floor_count", "house_area", "unit_id"])
            .agg(
                pl.col("money_room").first().alias("full_match_money_room"),
                pl.col("money_room").n_unique().alias("money_room_nunique"),
            )
        )
        # money_roomのユニーク数が1のもののみを使用（値が全て同じ場合のみ）
        self.full_match_lookup = full_match_all.filter(pl.col("money_room_nunique") == 1).drop("money_room_nunique")

    def transform(self, test_df: pl.DataFrame, preds: np.ndarray) -> np.ndarray:
        """後処理を適用"""
        # expm1で元のスケールに戻す
        preds_original = np.expm1(preds)

        # 面積正規化の逆変換（house_areaを掛け戻す）
        if self.cfg.target == "money_room" and self.cfg.get("target_normalize_by") == "house_area":
            house_area = test_df["house_area"].cast(pl.Float64).to_numpy()
            preds_original = preds_original * house_area

        # test_dfにunit_codeを追加
        test_with_code = test_df.with_columns(
            (pl.col("unit_id").cast(pl.String) + "_" + pl.col("unit_name").cast(pl.String))
            .alias("unit_code")
        )

        # predカラムを追加
        test_with_pred = test_with_code.with_columns(
            pl.Series("pred", preds_original)
        )

        # building_key を作成し、型を lookup に合わせて整形
        test_with_pred = self._make_building_key(test_with_pred)
        test_with_pred = test_with_pred.with_columns(
            pl.col("floor_count").cast(pl.Int64),
            pl.col("house_area").cast(pl.Float64).round(2),
            pl.col("unit_id").cast(pl.Int64),
        )

        # Full Match: (building_key, floor_count, house_area, unit_id) で join して置き換え
        test_with_pred = test_with_pred.join(
            self.full_match_lookup,
            on=["building_key", "floor_count", "house_area", "unit_id"],
            how="left",
        )

        # 置き換え可能件数をログ出力
        total_rows = test_with_pred.height
        full_match_count = test_with_pred.filter(pl.col("full_match_money_room").is_not_null()).height
        logger.info(
            f"Postprocess FullMatch available: {full_match_count}/{total_rows} ({full_match_count / total_rows:.2%})"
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
