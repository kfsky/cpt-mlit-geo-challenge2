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
        agg_column: str,
        agg_funcs=None,
        fillna=None,
    ):
        self.whole_df = whole_df
        self.key = key
        self.agg_column = agg_column
        self.agg_funcs = agg_funcs if agg_funcs is not None else ["mean"]
        self.fillna = fillna

    def fit(self, input_df: pl.DataFrame) -> pl.DataFrame:
        return self.transform(input_df)

    def transform(self, input_df: pl.DataFrame) -> pl.DataFrame:
        df = self.whole_df
        if self.fillna is not None:
            df = df.with_columns(pl.col(self.agg_column).fill_null(self.fillna))

        agg_exprs = []
        column_names = []
        for agg_func in self.agg_funcs:
            col_name = f"GP_{self.agg_column}@{self.key}_{agg_func}"
            column_names.append(col_name)
            if agg_func == "mean":
                agg_exprs.append(pl.col(self.agg_column).mean().alias(col_name))
            elif agg_func == "sum":
                agg_exprs.append(pl.col(self.agg_column).sum().alias(col_name))
            elif agg_func == "min":
                agg_exprs.append(pl.col(self.agg_column).min().alias(col_name))
            elif agg_func == "max":
                agg_exprs.append(pl.col(self.agg_column).max().alias(col_name))
            elif agg_func == "std":
                agg_exprs.append(pl.col(self.agg_column).std().alias(col_name))
            elif agg_func == "count":
                agg_exprs.append(pl.len().alias(col_name))

        group_df = df.group_by(self.key).agg(agg_exprs)
        output_df = input_df.select(self.key).join(group_df, on=self.key, how="left").drop(self.key)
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
