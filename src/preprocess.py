import polars as pl
from omegaconf import DictConfig
from loguru import logger


class Preprocessor:
    """データ前処理を行うクラス"""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg

    def transform(self, input_df: pl.DataFrame, is_train: bool = True) -> pl.DataFrame:
        """前処理パイプラインを実行"""
        df = input_df.clone()
        if is_train:
            df = self._remove_outliers(df)
            df = self._fix_money_room(df)
        df = self._extract_prefectures(df)
        df = self._convert_flags(df)
        df = self._convert_strings(df)
        df = self._create_group(df)
        df = self._create_special_flags(df)
        return df

    def _extract_prefectures(self, df: pl.DataFrame) -> pl.DataFrame:
        """都道府県・市区町村コードの抽出と結合"""
        return df.with_columns([
            pl.col("addr1_1").cast(pl.String).alias("prefecture"),
            (pl.col("addr1_1").cast(pl.String) + pl.col("addr1_2").cast(pl.String)).alias("city"),
        ]).drop(["addr1_1", "addr1_2"])

    def _convert_flags(self, df: pl.DataFrame) -> pl.DataFrame:
        """フラグ列を0/1に変換"""
        for col, mapping in self.cfg.dtype.flags.items():
            df = df.with_columns([
                pl.col(col).replace(mapping).alias(col)
            ])
        return df

    def _convert_strings(self, df: pl.DataFrame) -> pl.DataFrame:
        """カテゴリ列を文字列に変換"""
        for col in self.cfg.dtype.strings:
            df = df.with_columns([
                pl.col(col).cast(pl.String).alias(col)
            ])
        return df

    def _create_group(self, df: pl.DataFrame) -> pl.DataFrame:
        output_df = df.with_columns(
            (pl.col("post1").fill_null(0).cast(pl.String) + "-" + pl.col("post2").fill_null(0).cast(pl.String)).alias("post")
        )
        output_df = output_df.with_columns(
            (pl.col("post") + "_" + pl.col("floor_plan_code")).alias("mapping_group")
        )
        output_df = output_df.with_columns(
            (pl.col("floor_plan_code").cast(pl.Int64).alias("floor_plan_code_int"))
        )

        output_df = output_df.with_columns(
            (pl.col("building_id").cast(pl.String) + "_" + pl.col("floor_plan_code").cast(pl.String))
            .alias("build_floor_code")
        )

        # money_sonota: その他費用の合計
        output_df = output_df.with_columns(
            (
                pl.col("money_sonota1").fill_null(0)
                + pl.col("money_sonota2").fill_null(0)
                + pl.col("money_sonota3").fill_null(0)
            ).alias("money_sonota")
        )

        # 税金込み計算: money_kyoueki_tax/parking_money_taxが"1"の場合、1.1倍
        output_df = output_df.with_columns([
            pl.when(pl.col("money_kyoueki_tax") == "1")
            .then(pl.col("money_kyoueki").fill_null(0) * 1.1)
            .otherwise(pl.col("money_kyoueki").fill_null(0))
            .alias("money_kyoueki"),
            pl.when(pl.col("parking_money_tax") == "1")
            .then(pl.col("parking_money").fill_null(0) * 1.1)
            .otherwise(pl.col("parking_money").fill_null(0))
            .alias("parking_money"),
        ])

        # all_cost: 各種費用の合計（税込み後の値を使用）
        output_df = output_df.with_columns(
            (
                pl.col("money_kyoueki")
                + pl.col("parking_money")
                + pl.col("money_sonota").fill_null(0)
                + pl.col("money_shuuzen").fill_null(0)
                + pl.col("money_shuuzenkikin").fill_null(0)
            ).alias("all_cost")
        )

        # walk_distance1/2: 徒歩距離をkm換算 + バス時間（25km/h）を加算
        output_df = output_df.with_columns([
            (
                pl.col("walk_distance1").fill_null(0) / 80 / 1000
                + pl.col("bus_time1").fill_null(0) * 25 / 60
            ).alias("walk_distance1"),
            (
                pl.col("walk_distance2").fill_null(0) / 80 / 1000
                + pl.col("bus_time2").fill_null(0) * 25 / 60
            ).alias("walk_distance2"),
        ])

        return output_df

    def _create_special_flags(self, df: pl.DataFrame) -> pl.DataFrame:
        """特殊フラグの作成"""
        # 築年数の計算
        df = df.with_columns(
            (
                pl.col("target_ym").cast(pl.String).str.slice(0, 4).cast(pl.Int32)
                - pl.col("year_built").cast(pl.String).fill_null("0000").str.slice(0, 4).cast(pl.Int32)
            ).alias("year_of_construction")
        )

        # land_seigen_kokuchi_flag: 「告知事項」を含む場合1
        df = df.with_columns(
            pl.col("land_seigen")
            .cast(pl.String)
            .str.contains("告知事項")
            .fill_null(False)
            .cast(pl.Int8)
            .alias("land_seigen_kokuchi_flag")
        )

        # minato_flag: 港区(13103) + house_area + 築年数の条件
        # 条件は優先度順（5が最優先）
        df = df.with_columns(
            pl.when(
                (pl.col("city") == "13103") & (pl.col("house_area") >= 250)
            ).then(pl.lit(5))
            .when(
                (pl.col("city") == "13103")
                & (pl.col("house_area") >= 170)
                & (pl.col("year_of_construction") <= 30)
            ).then(pl.lit(4))
            .when(
                (pl.col("city") == "13103")
                & (pl.col("house_area") >= 120)
                & (pl.col("year_of_construction") <= 15)
            ).then(pl.lit(3))
            .when(
                (pl.col("city") == "13103") & (pl.col("house_area") >= 170)
            ).then(pl.lit(2))
            .when(
                (pl.col("city") == "13103") & (pl.col("house_area") >= 100)
            ).then(pl.lit(1))
            .otherwise(pl.lit(0))
            .cast(pl.Int8)
            .alias("minato_flag")
        )

        # shibuya_flag: 渋谷区(13113) + house_area + floor_plan_codeの条件
        df = df.with_columns(
            pl.when(
                (pl.col("city") == "13113")
                & (pl.col("house_area") >= 200)
                & (pl.col("floor_plan_code").cast(pl.Float64) >= 350)
            ).then(pl.lit(3))
            .when(
                (pl.col("city") == "13113")
                & (pl.col("house_area") >= 150)
                & (pl.col("floor_plan_code").cast(pl.Float64) >= 350)
            ).then(pl.lit(2))
            .when(
                (pl.col("city") == "13113")
                & (pl.col("house_area") >= 100)
                & (pl.col("house_area") < 150)
            ).then(pl.lit(1))
            .otherwise(pl.lit(0))
            .cast(pl.Int8)
            .alias("shibuya_flag")
        )

        # 23区のフラグ
        # prefectureが"13"かつ、cityの下3桁が"101"〜"123"の範囲
        df = df.with_columns(
            pl.when(
                (pl.col("prefecture") == "13")
                & (pl.col("city").str.slice(2, 3).cast(pl.Int32).is_between(101, 123))
            ).then(pl.lit(1))
            .otherwise(pl.lit(0))
            .cast(pl.Int8)
            .alias("tokyo_23ku_flag")
        )

        # stacking_region: 東京23区はcity、それ以外はprefecture
        df = df.with_columns(
            pl.when(pl.col("tokyo_23ku_flag") == 1)
            .then(pl.col("city"))
            .otherwise(pl.col("prefecture"))
            .alias("stacking_region")
        )

        return df

    def _remove_outliers(self, df: pl.DataFrame) -> pl.DataFrame:
        df = df.filter(pl.col("house_area") >= 10)
        return df

    def _fix_money_room(self, df: pl.DataFrame) -> pl.DataFrame:
        """money_room値の異常値を修正

        桁ずれなど異常なmoney_room値を持つレコードを正しい値に修正する。
        """
        df = df.with_columns(
            pl.when(pl.col("building_id") == 143784)
            .then(pl.lit(18800000))
            .when(pl.col("building_id") == 129577)
            .then(pl.lit(14400000))
            .when(pl.col("building_id") == 211873)
            .then(pl.lit(11380000))
            .otherwise(pl.col("money_room"))
            .alias("money_room")
        )
        # checkをする
        check_ids = [143784, 129577, 211873]
        for bid in check_ids:
            val = df.filter(pl.col("building_id") == bid).select(pl.col("money_room"))["money_room"][0]
            name = df.filter(pl.col("building_id") == bid).select(pl.col("building_name"))["building_name"][0]
            logger.info(f"building_id: {bid} name: {name} money_room: {val}")
            assert val in [18800000, 14400000, 11380000], f"money_room fix failed for building_id {bid}"
        return df
