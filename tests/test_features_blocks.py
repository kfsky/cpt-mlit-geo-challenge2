import polars as pl
import pytest

from src.features.features_blocks import (
    AggregationBlock,
    ContinuousBlock,
    CountEncodingBlock,
    LabelEncodingBlock,
    OneHotEncodingBlock,
    StringLengthBlock,
    WordCountBlock,
    WrapperBlock,
)


@pytest.fixture
def sample_df() -> pl.DataFrame:
    return pl.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "category": ["A", "B", "A", "C", "B"],
        "value": [10.0, 20.0, 30.0, 40.0, 50.0],
        "text": ["hello world", "foo bar baz", "test", "one two three four", "hi"],
    })


@pytest.fixture
def whole_df() -> pl.DataFrame:
    return pl.DataFrame({
        "id": [1, 2, 3, 4, 5, 6, 7],
        "category": ["A", "B", "A", "C", "B", "A", "C"],
        "value": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
    })


class TestContinuousBlock:
    def test_transform(self, sample_df: pl.DataFrame):
        block = ContinuousBlock(column="value")
        result = block.transform(sample_df)

        assert isinstance(result, pl.DataFrame)
        assert result.shape == (5, 1)
        assert "value" in result.columns
        assert result["value"].to_list() == [10.0, 20.0, 30.0, 40.0, 50.0]


class TestCountEncodingBlock:
    def test_transform(self, sample_df: pl.DataFrame, whole_df: pl.DataFrame):
        block = CountEncodingBlock(column="category", whole_df=whole_df)
        result = block.transform(sample_df)

        assert isinstance(result, pl.DataFrame)
        assert result.shape == (5, 1)
        assert "CE_category" in result.columns
        # whole_df: A=3, B=2, C=2
        # sample_df categories: A, B, A, C, B -> counts: 3, 2, 3, 2, 2
        assert result["CE_category"].to_list() == [3, 2, 3, 2, 2]


class TestOneHotEncodingBlock:
    def test_fit_and_transform(self, sample_df: pl.DataFrame):
        block = OneHotEncodingBlock(column="category", count_limit=0)
        result = block.fit(sample_df)

        assert isinstance(result, pl.DataFrame)
        # A=2, B=2, C=1, all > 0
        assert len(result.columns) == 3
        assert all(col.startswith("OHE_category=") for col in result.columns)

    def test_transform_with_count_limit(self, sample_df: pl.DataFrame):
        block = OneHotEncodingBlock(column="category", count_limit=1)
        result = block.fit(sample_df)

        # A=2, B=2 (both > 1), C=1 (not > 1)
        assert len(result.columns) == 2

    def test_transform_after_fit(self, sample_df: pl.DataFrame):
        block = OneHotEncodingBlock(column="category", count_limit=0)
        block.fit(sample_df)

        new_df = pl.DataFrame({"category": ["A", "B", "C", "D"]})
        result = block.transform(new_df)

        assert isinstance(result, pl.DataFrame)
        assert result.shape[0] == 4


class TestLabelEncodingBlock:
    def test_fit_and_transform(self, sample_df: pl.DataFrame, whole_df: pl.DataFrame):
        block = LabelEncodingBlock(column="category", whole_df=whole_df)
        result = block.fit(sample_df)

        assert isinstance(result, pl.DataFrame)
        assert result.shape == (5, 1)
        assert "LE_category" in result.columns
        # Check that values are encoded as integers
        assert result["LE_category"].dtype in [pl.Int64, pl.Int32, pl.UInt32, pl.UInt64]

    def test_handles_null_values(self, whole_df: pl.DataFrame):
        df_with_null = pl.DataFrame({
            "category": ["A", None, "B", "C", None],
        })
        block = LabelEncodingBlock(column="category", whole_df=whole_df)
        result = block.fit(df_with_null)

        assert isinstance(result, pl.DataFrame)
        assert result.shape == (5, 1)


class TestWrapperBlock:
    def test_transform(self, sample_df: pl.DataFrame):
        def custom_func(df: pl.DataFrame) -> pl.DataFrame:
            return df.select(pl.col("value") * 2)

        block = WrapperBlock(function=custom_func)
        result = block.transform(sample_df)

        assert isinstance(result, pl.DataFrame)
        assert result["value"].to_list() == [20.0, 40.0, 60.0, 80.0, 100.0]


class TestAggregationBlock:
    def test_transform_mean(self, sample_df: pl.DataFrame, whole_df: pl.DataFrame):
        block = AggregationBlock(
            whole_df=whole_df,
            key="category",
            agg_column="value",
            agg_funcs=["mean"],
        )
        result = block.transform(sample_df)

        assert isinstance(result, pl.DataFrame)
        assert result.shape == (5, 1)
        assert "GP_value@category_mean" in result.columns

    def test_transform_multiple_aggs(self, sample_df: pl.DataFrame, whole_df: pl.DataFrame):
        block = AggregationBlock(
            whole_df=whole_df,
            key="category",
            agg_column="value",
            agg_funcs=["mean", "sum", "min", "max"],
        )
        result = block.transform(sample_df)

        assert isinstance(result, pl.DataFrame)
        assert result.shape == (5, 4)
        assert "GP_value@category_mean" in result.columns
        assert "GP_value@category_sum" in result.columns
        assert "GP_value@category_min" in result.columns
        assert "GP_value@category_max" in result.columns

    def test_transform_with_fillna(self, whole_df: pl.DataFrame):
        df_with_null = whole_df.with_columns(
            pl.when(pl.col("id") == 1).then(None).otherwise(pl.col("value")).alias("value")
        )
        input_df = pl.DataFrame({"category": ["A", "B"]})

        block = AggregationBlock(
            whole_df=df_with_null,
            key="category",
            agg_column="value",
            agg_funcs=["mean"],
            fillna=0.0,
        )
        result = block.transform(input_df)

        assert isinstance(result, pl.DataFrame)
        assert result.shape == (2, 1)


class TestStringLengthBlock:
    def test_transform(self, sample_df: pl.DataFrame):
        block = StringLengthBlock(column="text")
        result = block.transform(sample_df)

        assert isinstance(result, pl.DataFrame)
        assert result.shape == (5, 1)
        assert "StringLength_text" in result.columns
        # "hello world"=11, "foo bar baz"=11, "test"=4, "one two three four"=18, "hi"=2
        assert result["StringLength_text"].to_list() == [11, 11, 4, 18, 2]


class TestWordCountBlock:
    def test_transform(self, sample_df: pl.DataFrame):
        block = WordCountBlock(column="text")
        result = block.transform(sample_df)

        assert isinstance(result, pl.DataFrame)
        assert result.shape == (5, 1)
        assert "WORDCOUNT_text" in result.columns
        # "hello world"=2, "foo bar baz"=3, "test"=1, "one two three four"=4, "hi"=1
        assert result["WORDCOUNT_text"].to_list() == [2, 3, 1, 4, 1]
