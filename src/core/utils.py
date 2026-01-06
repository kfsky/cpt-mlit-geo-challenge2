import os
import random
from contextlib import contextmanager
from time import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import tensorflow as tf
from matplotlib_venn import venn2
from sklearn.model_selection import KFold, GroupKFold
from tqdm import tqdm
from loguru import logger


def seed_everything(seed=71):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


class Serializer:
    @classmethod
    def dump(cls, value, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(value, path, compress=True)

    @classmethod
    def load(cls, path):
        try:
            return joblib.load(path)
        except ModuleNotFoundError as e:
            # NumPy 2.x互換性対応: numpy._core -> numpy.core へのリマップ
            if "numpy._core" in str(e) or "numpy.core" in str(e):
                import gzip
                import pickle

                # カスタムUnpicklerでNumPyモジュールパスをリマップ
                class NumpyBackwardsCompatUnpickler(pickle.Unpickler):
                    def find_class(self, module, name):
                        # NumPy 2.x -> 1.x 互換性マッピング
                        # numpy._core.* を numpy.core.* へリマップ
                        if module.startswith("numpy._core"):
                            module = module.replace("numpy._core", "numpy.core")
                        return super().find_class(module, name)

                # ファイルを読み込み、カスタムUnpicklerで復元
                try:
                    with gzip.open(path, "rb") as f:
                        return NumpyBackwardsCompatUnpickler(f).load()
                except gzip.BadGzipFile:
                    with open(path, "rb") as f:
                        return NumpyBackwardsCompatUnpickler(f).load()
            raise


# venn
def plot_intersection(left, right, column, set_labels, ax=None):
    left_set = set(left[column])
    right_set = set(right[column])
    venn2(subsets=(left_set, right_set), set_labels=set_labels, ax=ax)
    return ax


def plot_right_left_intersection(train_df, test_df, columns='__all__'):
    if columns == '__all__':
        columns = set(train_df.columns) & set(test_df.columns)

    columns = list(columns)
    nfigs = len(columns)
    ncols = 6
    nrows = - (-nfigs//ncols)
    fig, axes = plt.subplots(figsize=(3*ncols, 3*nrows), ncols=ncols, nrows=nrows)
    axes = np.ravel(axes)
    for c, ax in zip(columns, axes):
        plot_intersection(train_df, test_df, column=c, set_labels=('Train', "Test"),ax=ax)
        ax.set_title(c)
    return fig, ax


@contextmanager
def timer(logger=None, format_str='{:.3f}[s]', prefix=None, suffix=None):
    if prefix:
        format_str = str(prefix) + format_str
    if suffix:
        format_str = format_str + str(suffix)
    start = time()
    yield
    d = time() - start
    out_str = format_str.format(d)
    if logger:
        logger.info(out_str)
    else:
        print(out_str)


def get_function(block, is_train):
    mapping = {
        True: 'fit',
        False: 'transform'
    }
    s = mapping.get(is_train)
    return getattr(block, s)


def to_feature(input_df: pl.DataFrame, blocks, is_train=False) -> pl.DataFrame:
    out_dfs = []

    for block in tqdm(blocks, total=len(blocks)):
        func = get_function(block, is_train)

        _df = func(input_df)
        assert len(_df) == len(input_df), func.__name__
        out_dfs.append(_df)

    return pl.concat(out_dfs, how="horizontal")


def make_kf(train_x, train_y, n_splits, random_state=71):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    # polars DataFrame/Seriesの場合はNumPy配列に変換
    x = train_x.to_numpy() if hasattr(train_x, 'to_numpy') else train_x
    y = train_y.to_numpy() if hasattr(train_y, 'to_numpy') else train_y
    return list(kf.split(x, y))


def make_gkf(train_x, train_y, n_splits, groups, random_state=71):
    gkf = GroupKFold(n_splits=n_splits)
    x = train_x.to_numpy() if hasattr(train_x, 'to_numpy') else train_x
    y = train_y.to_numpy() if hasattr(train_y, 'to_numpy') else train_y
    g = groups.to_numpy() if hasattr(groups, 'to_numpy') else groups
    return list(gkf.split(x, y, g))


def result_plot(train_y, oof, cfg):
    name = "result"
    fig, ax = plt.subplots(figsize=(8, 8))
    # polars SeriesをnumPy配列に変換
    y_data = train_y.to_numpy() if hasattr(train_y, 'to_numpy') else train_y
    oof_data = oof if isinstance(oof, np.ndarray) else np.array(oof)
    sns.histplot(y_data, label='train_y', color='orange', kde=True)
    sns.histplot(oof_data, label='oof', kde=True)
    ax.legend()
    ax.grid()
    ax.set_title(name)
    fig.tight_layout()
    fig.savefig(os.path.join(cfg.paths.reports, f'{name}.png'), dpi=120)
    plt.show()


def scatter_plot(train_y, oof, cfg, name="scatter"):
    """予測値と目的変数の散布図を作成して保存する"""
    fig, ax = plt.subplots(figsize=(8, 8))

    # polars SeriesをnumPy配列に変換
    y_data = train_y.to_numpy() if hasattr(train_y, 'to_numpy') else train_y
    oof_data = oof if isinstance(oof, np.ndarray) else np.array(oof)

    # 散布図
    ax.scatter(y_data, oof_data, alpha=0.5, s=10)

    # 対角線（理想的な予測）
    min_val = min(y_data.min(), oof_data.min())
    max_val = max(y_data.max(), oof_data.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='ideal', linewidth=2)

    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.legend()
    ax.grid(True)
    ax.set_title(name)
    ax.set_aspect('equal', adjustable='box')

    fig.tight_layout()
    fig.savefig(os.path.join(cfg.paths.reports, f'{name}.png'), dpi=120)
    plt.show()


def reduce_memory_usage_pl(df, name):
    """ Reduce memory usage by polars dataframe {df} with name {name} by changing its data types.
        Original pandas version of this function: https://www.kaggle.com/code/arjanso/reducing-dataframe-memory-size-by-65 """
    logger.info(f"Memory usage of dataframe {name} is {round(df.estimated_size('mb'), 2)} MB")
    Numeric_Int_types = [pl.Int8,pl.Int16,pl.Int32,pl.Int64]
    Numeric_Float_types = [pl.Float32,pl.Float64]
    for col in df.columns:
        col_type = df[col].dtype
        c_min = df[col].min()
        c_max = df[col].max()
        if col_type in Numeric_Int_types:
            if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                df = df.with_columns(df[col].cast(pl.Int8))
            elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                df = df.with_columns(df[col].cast(pl.Int16))
            elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                df = df.with_columns(df[col].cast(pl.Int32))
            elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                df = df.with_columns(df[col].cast(pl.Int64))
        elif col_type in Numeric_Float_types:
            if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                df = df.with_columns(df[col].cast(pl.Float32))
            else:
                pass
        elif col_type == pl.Utf8:
            df = df.with_columns(df[col].cast(pl.Categorical))
        else:
            pass
    logger.info(f"Memory usage of dataframe {name} became {round(df.estimated_size('mb'), 2)} MB")
    return df
