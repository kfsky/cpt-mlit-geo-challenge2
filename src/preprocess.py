import polars as pl
from omegaconf import DictConfig


class Preprocessor:
    """データ前処理を行うクラス"""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        """前処理パイプラインを実行"""
        df = input_df.clone()
        df = self._convert_flags(df)
        df = self._convert_strings(df)
        df = self._create_group(df)
        return df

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

        return output_df
