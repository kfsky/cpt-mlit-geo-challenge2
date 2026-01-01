import polars as pl
from sklearn.preprocessing import LabelEncoder

from src.core.base_feature import BaseBlock


class ContinuousBlock(BaseBlock):
    def __init__(self, column):
        self.column = column

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        return input_df.select(pl.col(self.column))


class CountEncodingBlock(BaseBlock):
    def __init__(self, column: str, whole_df: pl.DataFrame):
        self.column = column
        self.whole_df = whole_df

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        c = self.column
        vc = self.whole_df.group_by(c).agg(pl.len().alias("count"))
        output_df = input_df.select(c).join(vc, on=c, how="left").select(
            pl.col("count").alias(f"CE_{c}")
        )
        return output_df


class OneHotEncodingBlock(BaseBlock):
    def __init__(self, column, count_limit: int):
        self.column = column
        self.count_limit = count_limit

    def fit(self, input_df: pl.DataFrame, y=None) -> pl.DataFrame:
        vc = input_df.select(self.column).drop_nulls().group_by(self.column).agg(pl.len().alias("count"))
        cats_df = vc.filter(pl.col("count") > self.count_limit)
        self.cats_ = cats_df.select(self.column).to_series().to_list()
        return self.transform(input_df)

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        col = self.column
        output_df = input_df.select(col).with_row_index("__idx__")

        dummies_list = []
        for cat in self.cats_:
            col_name = f"OHE_{col}={cat}"
            dummy_col = (pl.col(col) == cat).cast(pl.UInt8).alias(col_name)
            dummies_list.append(dummy_col)

        if dummies_list:
            output_df = output_df.select(dummies_list)
        else:
            output_df = pl.DataFrame()

        return output_df


class LabelEncodingBlock(BaseBlock):
    def __init__(self, column: str, whole_df: pl.DataFrame):
        self.column = column
        self.le = LabelEncoder()
        self.whole_df = whole_df

    def fit(self, input_df: pl.DataFrame, y=None) -> pl.DataFrame:
        self.le.fit(self.whole_df.select(self.column).fill_null("nan").to_series().to_list())
        return self.transform(input_df)

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        c = self.column
        filled = input_df.select(c).fill_null("nan").to_series().to_list()
        encoded = self.le.transform(filled)
        output_df = pl.DataFrame({f"LE_{c}": encoded})
        return output_df


class WrapperBlock(BaseBlock):
    def __init__(self, function):
        self.function = function

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        return self.function(input_df)


class AggregationBlock(BaseBlock):
    def __init__(
        self,
        whole_df: pl.DataFrame,
        key: str,
        agg_columns: list[str] | None = None,
        agg_column: str | None = None,
        agg_funcs: list[str] | None = None,
        fillna: float | None = None,
    ):
        self.whole_df = whole_df
        self.key = key
        if agg_columns is not None:
            self.agg_columns = agg_columns
        elif agg_column is not None:
            self.agg_columns = [agg_column]
        else:
            raise ValueError("agg_columns or agg_column must be specified")
        self.agg_funcs = agg_funcs if agg_funcs is not None else ["mean"]
        self.fillna = fillna

    def fit(self, input_df: pl.DataFrame) -> pl.DataFrame:
        return self.transform(input_df)

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        df = self.whole_df
        if self.fillna is not None:
            df = df.with_columns([
                pl.col(col).fill_null(self.fillna) for col in self.agg_columns
            ])

        agg_exprs = []
        for agg_col in self.agg_columns:
            for agg_func in self.agg_funcs:
                col_name = f"GP_{agg_col}@{self.key}_{agg_func}"
                if agg_func == "mean":
                    agg_exprs.append(pl.col(agg_col).mean().alias(col_name))
                elif agg_func == "sum":
                    agg_exprs.append(pl.col(agg_col).sum().alias(col_name))
                elif agg_func == "min":
                    agg_exprs.append(pl.col(agg_col).min().alias(col_name))
                elif agg_func == "max":
                    agg_exprs.append(pl.col(agg_col).max().alias(col_name))
                elif agg_func == "std":
                    agg_exprs.append(pl.col(agg_col).std().alias(col_name))
                elif agg_func == "count":
                    agg_exprs.append(pl.len().alias(col_name))

        group_df = df.group_by(self.key).agg(agg_exprs)
        output_df = input_df.select(self.key).join(group_df, on=self.key, how="left").drop(self.key)
        return output_df


class DiffFromAggBlock(BaseBlock):
    """元の値と集約統計量の差分を計算するBlock"""

    def __init__(
        self,
        whole_df: pl.DataFrame,
        key: str,
        agg_columns: list[str] | None = None,
        agg_column: str | None = None,
        agg_funcs: list[str] | None = None,
        fillna: float | None = None,
    ):
        self.whole_df = whole_df
        self.key = key
        if agg_columns is not None:
            self.agg_columns = agg_columns
        elif agg_column is not None:
            self.agg_columns = [agg_column]
        else:
            raise ValueError("agg_columns or agg_column must be specified")
        self.agg_funcs = agg_funcs if agg_funcs is not None else ["mean"]
        self.fillna = fillna

    def fit(self, input_df: pl.DataFrame) -> pl.DataFrame:
        return self.transform(input_df)

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        df = self.whole_df
        if self.fillna is not None:
            df = df.with_columns([
                pl.col(col).fill_null(self.fillna) for col in self.agg_columns
            ])

        agg_exprs = []
        agg_col_names = []
        for agg_col in self.agg_columns:
            for agg_func in self.agg_funcs:
                col_name = f"_agg_{agg_col}_{agg_func}"
                agg_col_names.append((agg_col, agg_func, col_name))
                if agg_func == "mean":
                    agg_exprs.append(pl.col(agg_col).mean().alias(col_name))
                elif agg_func == "sum":
                    agg_exprs.append(pl.col(agg_col).sum().alias(col_name))
                elif agg_func == "min":
                    agg_exprs.append(pl.col(agg_col).min().alias(col_name))
                elif agg_func == "max":
                    agg_exprs.append(pl.col(agg_col).max().alias(col_name))
                elif agg_func == "std":
                    agg_exprs.append(pl.col(agg_col).std().alias(col_name))
                elif agg_func == "median":
                    agg_exprs.append(pl.col(agg_col).median().alias(col_name))
                elif agg_func == "var":
                    agg_exprs.append(pl.col(agg_col).var().alias(col_name))

        group_df = df.group_by(self.key).agg(agg_exprs)

        # input_dfにインデックスを付与して行順序を保持
        cols_to_keep = [self.key] + self.agg_columns
        input_with_idx = input_df.select(cols_to_keep).with_row_index("__idx__")
        joined_df = input_with_idx.join(group_df, on=self.key, how="left")
        joined_df = joined_df.sort("__idx__").drop("__idx__")

        # 差分を計算
        diff_exprs = []
        for agg_col, agg_func, temp_col_name in agg_col_names:
            diff_col_name = f"DIFF_{agg_col}@{self.key}_{agg_func}"
            diff_exprs.append(
                (pl.col(agg_col) - pl.col(temp_col_name)).alias(diff_col_name)
            )

        output_df = joined_df.select(diff_exprs)
        return output_df


class StringLengthBlock(BaseBlock):
    def __init__(self, column):
        self.column = column

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        output_df = input_df.select(
            pl.col(self.column).str.len_chars().alias(f"StringLength_{self.column}")
        )
        return output_df


class WordCountBlock(BaseBlock):
    def __init__(self, column: str):
        self.column = column

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        output_df = input_df.select(
            pl.col(self.column)
            .cast(pl.Utf8)
            .str.split(" ")
            .list.len()
            .alias(f"WORDCOUNT_{self.column}")
        )
        return output_df


class BuildYearBlock(BaseBlock):
    def __init__(self, target_column: str, build_column: str):
        self.target_column = target_column
        self.build_column = build_column

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        # copy
        _input_df = input_df.clone()
        _input_df = _input_df.with_columns(
            pl.col(self.target_column).cast(pl.String).str.slice(0, 4).cast(pl.Int32).alias(self.target_column),
            pl.col(self.build_column).cast(pl.String).fill_null("0000").str.slice(0, 4)\
                .cast(pl.Int32).alias(self.build_column),
        )
        output_df = _input_df.select(
            (pl.col(self.target_column) - pl.col(self.build_column)).alias(f"BUILD_YEAR_DIFF_{self.build_column}")
        )
        return output_df


class UsableDateBlock(BaseBlock):
    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        _input_df = input_df.clone()
        _input_df = _input_df.with_columns(
            pl.col("usable_date").cast(pl.String).fill_null(pl.col("target_ym").cast(pl.String))
        )

        _input_df = _input_df.with_columns(
            pl.col("usable_date")
            .str.replace_all("210908", "201908")
            .str.replace_all("210912", "201912")
            .str.replace_all("220203", "202203")
            .str.replace_all("901909", "201909")
            .alias("usable_date")
        )
        _input_df = _input_df.with_columns(
            pl.col("usable_date").str.to_date(format="%Y%m").alias("usable_date"),
            pl.col("target_ym").cast(pl.String).str.to_date(format="%Y%m").alias("target_ym"),
        )
        # 差分計算
        output_df = _input_df.select(
            (
                (pl.col("usable_date").dt.year() - pl.col("target_ym").dt.year()) * 12
                + (pl.col("usable_date").dt.month() - pl.col("target_ym").dt.month())
            ).alias("USABLE_DATE_DIFF")
        )
        return output_df

class DiffDateBlock(BaseBlock):
    def __init__(self, column: str):
        self.column = column

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        _input_df = input_df.clone()
        _input_df = _input_df.with_columns(
            pl.col(self.column).cast(pl.String).fill_null("210012").str.to_date(format="%Y%m").alias(self.column),
            pl.col("target_ym").cast(pl.String).str.to_date(format="%Y%m").alias("target_ym")
        )

        output_df = _input_df.select(
            (
                (pl.col(self.column).dt.year() - pl.col("target_ym").dt.year()) * 12
                + (pl.col(self.column).dt.month() - pl.col("target_ym").dt.month())
            ).alias(f"MONTH_DIFF_FROM_target_ym_TO_{self.column}")
        )

        return output_df


class ArithmeticCrossBlock(BaseBlock):
    """2つのカラム間で四則演算を行うBlock"""

    def __init__(
        self,
        column1: str,
        column2: str,
        operations: list[str] | None = None,
    ):
        self.column1 = column1
        self.column2 = column2
        self.operations = operations if operations is not None else ["+", "-", "*", "/"]

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        output_cols = []

        col1 = input_df[self.column1]
        col2 = input_df[self.column2]

        op_name_map = {
            "+": "add",
            "-": "sub",
            "*": "mul",
            "/": "div",
        }

        for op in self.operations:
            op_name = op_name_map.get(op, op)
            col_name = f"CROSS_{self.column1}_{op_name}_{self.column2}"

            if op == "+":
                output_cols.append((col1 + col2).alias(col_name))
            elif op == "-":
                output_cols.append((col1 - col2).alias(col_name))
            elif op == "*":
                output_cols.append((col1 * col2).alias(col_name))
            elif op == "/":
                output_cols.append((col1 / (col2 + 1e-15)).alias(col_name))

        return input_df.select(output_cols)


class GrowthRateBlock(BaseBlock):
    """時系列データの成長率と差分を計算するBlock"""

    def __init__(
        self,
        current_column: str,
        past_column: str,
        operations: list[str] | None = None,
        epsilon: float = 1e-10,
    ):
        self.current_column = current_column
        self.past_column = past_column
        self.operations = operations if operations else ["rate", "diff"]
        self.epsilon = epsilon

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        current = pl.col(self.current_column)
        past = pl.col(self.past_column)

        output_cols = []

        for op in self.operations:
            if op == "rate":
                col_name = f"GROWTH_RATE_{self.current_column}_vs_{self.past_column}"
                output_cols.append(
                    ((current - past) / (past.abs() + self.epsilon)).alias(col_name)
                )
            elif op == "diff":
                col_name = f"GROWTH_DIFF_{self.current_column}_vs_{self.past_column}"
                output_cols.append((current - past).alias(col_name))
            elif op == "ratio":
                col_name = f"RATIO_{self.current_column}_vs_{self.past_column}"
                output_cols.append(
                    (current / (past.abs() + self.epsilon)).alias(col_name)
                )

        return input_df.select(output_cols)


class StationUsersSumBlock(BaseBlock):
    """2駅の乗降客数を合計し、トレンド特徴量を計算するBlock"""

    def __init__(
        self,
        latest_cols: tuple[str, str] | None = None,
        lag_cols: dict[str, tuple[str, str]] | None = None,
        operations: list[str] | None = None,
        epsilon: float = 1e-10,
    ):
        self.latest_cols = latest_cols or ("station_users_latest_1", "station_users_latest_2")
        self.lag_cols = lag_cols or {
            "1y": ("station_users_1y_ago_1", "station_users_1y_ago_2"),
            "2y": ("station_users_2y_ago_1", "station_users_2y_ago_2"),
            "3y": ("station_users_3y_ago_1", "station_users_3y_ago_2"),
        }
        self.operations = operations or ["sum", "diff", "ratio", "rate"]
        self.epsilon = epsilon

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        output_cols = []

        # 最新の合計
        latest_sum = (
            pl.col(self.latest_cols[0]).fill_null(0) +
            pl.col(self.latest_cols[1]).fill_null(0)
        )

        if "sum" in self.operations:
            output_cols.append(latest_sum.alias("station_users_latest_sum"))

        # 各ラグ期間の合計とトレンド
        for lag_tag, (col1, col2) in self.lag_cols.items():
            lag_sum = (
                pl.col(col1).fill_null(0) +
                pl.col(col2).fill_null(0)
            )

            if "sum" in self.operations:
                output_cols.append(lag_sum.alias(f"station_users_{lag_tag}_ago_sum"))

            if "diff" in self.operations:
                col_name = f"station_users_sum_diff_{lag_tag}"
                output_cols.append((latest_sum - lag_sum).alias(col_name))

            if "ratio" in self.operations:
                col_name = f"station_users_sum_ratio_{lag_tag}"
                output_cols.append(
                    (latest_sum / (lag_sum.abs() + self.epsilon)).alias(col_name)
                )

            if "rate" in self.operations:
                col_name = f"station_users_sum_growth_{lag_tag}"
                output_cols.append(
                    ((latest_sum - lag_sum) / (lag_sum.abs() + self.epsilon)).alias(col_name)
                )

        return input_df.select(output_cols)


class WardPotentialBlock(BaseBlock):
    """各市区町村の重心からの逆距離（ポテンシャル）を計算するBlock"""

    def __init__(
        self,
        whole_df: pl.DataFrame,
        city_column: str = "city",
        lon_column: str = "lon",
        lat_column: str = "lat",
        epsilon: float = 1e-10,
    ):
        self.whole_df = whole_df
        self.city_column = city_column
        self.lon_column = lon_column
        self.lat_column = lat_column
        self.epsilon = epsilon
        self._city_centroids: dict[str, tuple[float, float]] = {}

    def fit(self, input_df: pl.DataFrame) -> pl.DataFrame:
        """各市区町村の重心座標を計算"""
        df = self.whole_df

        self._city_centroids = {}
        centroids = (
            df.filter(
                pl.col(self.lon_column).is_not_null() &
                pl.col(self.lat_column).is_not_null()
            )
            .group_by(self.city_column)
            .agg([
                pl.col(self.lon_column).mean().alias("centroid_lon"),
                pl.col(self.lat_column).mean().alias("centroid_lat"),
            ])
        )

        for row in centroids.iter_rows(named=True):
            self._city_centroids[row[self.city_column]] = (
                row["centroid_lon"],
                row["centroid_lat"],
            )

        return self.transform(input_df)

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        """各市区町村の重心からの逆距離を計算"""
        if not self._city_centroids:
            return pl.DataFrame()

        potential_exprs = []
        for city_code, (center_lon, center_lat) in self._city_centroids.items():
            col_name = f"POTENTIAL_{city_code}"
            dist_expr = (
                (pl.col(self.lon_column) - center_lon).pow(2) +
                (pl.col(self.lat_column) - center_lat).pow(2)
            ).sqrt()
            potential_expr = (1.0 / (dist_expr + self.epsilon)).alias(col_name)
            potential_exprs.append(potential_expr)

        return input_df.select(potential_exprs)


class MultiLabelEncodingBlock(BaseBlock):
    """'/'区切りのマルチラベルカラムをワンホット展開するBlock"""

    def __init__(
        self,
        column: str,
        whole_df: pl.DataFrame,
        separator: str = "/",
        count_limit: int = 100,
    ):
        self.column = column
        self.whole_df = whole_df
        self.separator = separator
        self.count_limit = count_limit
        self.labels_: list[str] = []

    def fit(self, input_df: pl.DataFrame) -> pl.DataFrame:
        """全データから全ユニークラベルを抽出し、出現頻度でフィルタリング"""
        all_values = (
            self.whole_df.select(self.column)
            .to_series()
            .cast(pl.String)
            .fill_null("")
            .str.split(self.separator)
            .explode()
        )
        all_values = all_values.filter(all_values != "")

        value_counts = all_values.value_counts()

        self.labels_ = (
            value_counts
            .filter(pl.col("count") >= self.count_limit)
            .select(self.column)
            .to_series()
            .to_list()
        )

        return self.transform(input_df)

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        """各ラベルの存在を0/1でエンコード"""
        if not self.labels_:
            return pl.DataFrame()

        col_series = (
            input_df.select(self.column)
            .to_series()
            .cast(pl.String)
            .fill_null("")
        )

        output_cols = []
        for label in self.labels_:
            col_name = f"{self.column}_{label}"
            escaped_sep = self.separator.replace("/", r"\/")
            escaped_label = label.replace(".", r"\.").replace("(", r"\(").replace(")", r"\)")
            pattern = f"(^|{escaped_sep}){escaped_label}($|{escaped_sep})"
            output_cols.append(
                col_series.str.contains(pattern)
                .cast(pl.UInt8)
                .alias(col_name)
            )

        return pl.DataFrame(output_cols)


class PolynomialBlock(BaseBlock):
    """多項式特徴量を生成するBlock"""

    def __init__(
        self,
        column: str,
        degrees: list[int] | None = None,
    ):
        self.column = column
        self.degrees = degrees if degrees is not None else [2]

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        output_cols = []

        for degree in self.degrees:
            col_name = f"POLY_{self.column}_deg{degree}"
            output_cols.append(
                pl.col(self.column).pow(degree).alias(col_name)
            )

        return input_df.select(output_cols)
