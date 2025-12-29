from dataclasses import dataclass
from pathlib import Path

import numpy as np
from loguru import logger
import polars as pl
import typer
from scipy import stats
from sklearn.linear_model import LinearRegression
from tqdm import tqdm


@dataclass
class InterpolationResult:
    """補間結果を格納するデータクラス"""

    submission: pl.DataFrame  # 補間後の submission
    full_match_ids: dict[int, float]  # Full Match で埋められた ID と値
    regression_ids: dict[int, float]  # 回帰補間で埋められた ID と値（R² >= 0.8 のみ）

# カラム名定数
COL_BUILDING_ID = "building_id"
COL_ROOM_FLOOR = "room_floor"
COL_UNIT_AREA = "unit_area"
COL_FLOOR_PLAN = "floor_plan_code"
COL_FLOOR_COUNT = "floor_count"
COL_TARGET = "money_room"

# マッチングに使用するカラム
MATCH_COLS = [COL_UNIT_AREA, COL_ROOM_FLOOR, COL_BUILDING_ID]

# 定数
FLOOR_CONST = 1000
ANOMALY_THRES = 2 * FLOOR_CONST


app = typer.Typer()


def load_data(
    train_path: str, test_path: str, submission_path: str
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """データを読み込む"""
    train = pl.read_csv(train_path, infer_schema_length=100000)
    test = pl.read_csv(test_path, infer_schema_length=100000)
    submission = pl.read_csv(submission_path, has_header=False, new_columns=["id", "pred"])
    return train, test, submission


def step_search(values: np.ndarray, step: float = 0.2) -> np.ndarray:
    """値をステップごとにグループ化"""
    sorted_indices = np.argsort(values)
    border = values[sorted_indices[0]]
    group = np.zeros(len(values), dtype=np.uint8)
    current_group = 0

    for idx in sorted_indices:
        if values[idx] <= border + step:
            group[idx] = current_group
            border = values[idx]
        else:
            current_group += 1
            group[idx] = current_group
            border = values[idx]

    return group


def remove_outlier(
    x_train: np.ndarray, y: np.ndarray, floors: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """外れ値を除去"""
    group = step_search(y, step=10000)
    mode_result = stats.mode(group, keepdims=False)
    m = mode_result.mode

    mask = group == m
    x_train = x_train[mask, :]
    y = y[mask]

    if floors is not None:
        floors = floors[mask]
        return x_train, y, floors
    else:
        return x_train, y


def interpolate_predictions(
    train: pl.DataFrame,
    test: pl.DataFrame,
    submission: pl.DataFrame,
    r2_threshold: float = 0.8,
) -> InterpolationResult:
    """Internal Regressionによる予測値の補間

    Args:
        train: 訓練データ
        test: テストデータ
        submission: 予測結果
        r2_threshold: 回帰補間で使用する R² スコアの閾値

    Returns:
        InterpolationResult: 補間結果（submission, full_match_ids, regression_ids）
    """
    # trainとtestで共通のbuilding_idを特定
    train_ids = set(train.select(COL_BUILDING_ID).unique().to_series().to_list())
    test_ids = set(test.select(COL_BUILDING_ID).unique().to_series().to_list())
    common_ids = train_ids & test_ids

    logger.info(f"train buildings: {len(train_ids)}")
    logger.info(f"test buildings: {len(test_ids)}")
    logger.info(f"common buildings: {len(common_ids)}")

    # testにsubmissionの予測値をマージ
    test = test.with_columns(submission.select("pred"))

    # Full Match: trainの同一(building_id, room_floor, unit_area)で穴埋め
    train_mini = (
        train.select([COL_TARGET] + MATCH_COLS)
        .group_by(MATCH_COLS)
        .agg(pl.col(COL_TARGET).mean().alias(COL_TARGET))
    )
    _test = test.select(["id"] + MATCH_COLS + ["pred"]).join(train_mini, on=MATCH_COLS, how="left")

    # Full Matchで埋められたIDと値を取得
    full_match_df = _test.filter(pl.col(COL_TARGET).is_not_null()).select(["id", COL_TARGET])
    full_match_ids: dict[int, float] = {
        row[0]: row[1] for row in full_match_df.iter_rows()
    }
    full_match_count = len(full_match_ids)
    logger.info(f"Full Match count: {full_match_count}")

    # Full Matchで埋まらなかったもののみ回帰補間対象
    null_mask = _test.select(pl.col(COL_TARGET).is_null()).to_series()

    # 回帰に必要なカラム
    Xy_all = train.filter(
        pl.col(COL_BUILDING_ID).is_in(list(common_ids))
    ).select([COL_BUILDING_ID, COL_ROOM_FLOOR, COL_UNIT_AREA, COL_FLOOR_PLAN, COL_FLOOR_COUNT, COL_TARGET])

    # null_mask を test に適用するために with_row_index を使用
    test_with_idx = test.with_row_index("__row_idx__")
    null_indices = test_with_idx.filter(null_mask).select("__row_idx__").to_series().to_list()

    X_test_all = test.filter(
        pl.col(COL_BUILDING_ID).is_in(list(common_ids))
    ).with_row_index("__row_idx__").filter(
        pl.col("__row_idx__").is_in(null_indices)
    ).select(["id", COL_BUILDING_ID, COL_ROOM_FLOOR, COL_FLOOR_COUNT, COL_UNIT_AREA, COL_FLOOR_PLAN])

    logger.info(f"Regression target count: {len(X_test_all)}")

    interpolated_count = 0

    # Polars DataFrameをNumPy配列に変換してループ
    X_test_rows = X_test_all.to_numpy()

    # 補間結果を蓄積する辞書（id -> y_test）
    interpolated_results: dict[int, float] = {}
    # 回帰補間で R² >= r2_threshold の結果のみを蓄積
    regression_results: dict[int, float] = {}

    # Xy_all を building_id でグループ化して辞書にキャッシュ
    Xy_all_np = Xy_all.to_numpy()
    Xy_all_building_ids = Xy_all.select(COL_BUILDING_ID).to_series().to_list()
    building_id_to_rows: dict = {}
    for idx, bid in enumerate(Xy_all_building_ids):
        if bid not in building_id_to_rows:
            building_id_to_rows[bid] = []
        building_id_to_rows[bid].append(idx)

    for i, row in enumerate(tqdm(X_test_rows, desc="Interpolating")):
        this_id = row[0]  # id
        this_building_id = row[1]
        this_floor = row[2]
        max_floor = row[3]
        this_area = row[4]
        this_floorplan = row[5]

        y_test = None

        # 同一ビルのデータを取得
        if this_building_id not in building_id_to_rows:
            continue
        row_indices = building_id_to_rows[this_building_id]
        Xy = Xy_all_np[row_indices]
        if len(Xy) == 0:
            continue

        match_areas = abs(Xy[:, 2] / this_area - 1) < 0.01

        # 高さに応じた閾値調整
        if max_floor is not None and max_floor <= 15:
            anomaly_thres = FLOOR_CONST
        else:
            anomaly_thres = ANOMALY_THRES

        if np.sum(match_areas) > 0:
            # Area Match
            x_train = Xy[match_areas, :-1]
            floors = x_train[:, 1]
            areas = x_train[:, 2]
            floor_counts = x_train[:, 4]
            y = Xy[match_areas, -1]

            if len(np.unique(floors)) == 1:
                # 同一ビルで階数が1種類のみ: 経験的調整
                diff_floor = this_floor - x_train[0, 1]
                if max_floor is not None and diff_floor > max_floor / 3:
                    diff_floor = int(max_floor / 3)
                y_test = np.mean(y) + diff_floor * FLOOR_CONST

            else:
                # 同一ビルで階数が複数: 回帰（unit_area, floor_countの2変数）
                if y[np.argmax(floors)] >= y[np.argmin(floors)]:
                    # 最上階が最下階より高い（正常な傾向）

                    if len(np.unique(floors)) > 3 and max_floor is not None and not np.isnan(max_floor):
                        x_train_reg = np.column_stack([areas, floor_counts])
                        x_test_reg = np.array([[this_area, max_floor]])
                        # NaN値をフィルタリング（データ数10以上で回帰）
                        valid_mask = ~np.isnan(y) & ~np.isnan(x_train_reg).any(axis=1)
                        if np.sum(valid_mask) >= 10:
                            x_train_reg_valid = x_train_reg[valid_mask, :]
                            y_valid = y[valid_mask]
                            reg = LinearRegression().fit(x_train_reg_valid, y_valid)
                            r2_score = reg.score(x_train_reg_valid, y_valid)
                            y_test = reg.predict(x_test_reg)[0]
                            # R² >= r2_threshold の場合のみ回帰補間として記録
                            if r2_score >= r2_threshold:
                                regression_results[int(this_id)] = y_test

                    if y_test is None:
                        # 2点補間
                        x1 = max(floors)
                        x0 = min(floors)
                        y1 = y[np.argmax(floors)]
                        y0 = y[np.argmin(floors)]
                        slope = (y1 - y0) / (x1 - x0)
                        if slope <= anomaly_thres:
                            y_test = ((x1 - this_floor) * y0 + (this_floor - x0) * y1) / (x1 - x0)
                        else:
                            # 最近傍
                            nearest = np.argmin(abs(this_floor - floors))
                            diff_floor = this_floor - floors[nearest]
                            if max_floor is not None and diff_floor > max_floor / 3:
                                diff_floor = int(max_floor / 3)
                            y_test = y[nearest] + diff_floor * anomaly_thres

                else:
                    # 異常な傾向（外れ値の可能性）
                    if max(y) / min(y) > 1.25:
                        x_train, y, floors = remove_outlier(x_train, y, floors)

                    # 最近傍
                    if len(floors) > 0:
                        nearest = np.argmin(abs(this_floor - floors))
                        diff_floor = this_floor - floors[nearest]
                        if max_floor is not None and diff_floor > max_floor / 3:
                            diff_floor = int(max_floor / 3)
                        y_test = y[nearest] + diff_floor * FLOOR_CONST

        else:
            # No Area Match
            areas = Xy[:, 2]
            floors = Xy[:, 1]
            floorplans = Xy[:, 3]
            floor_counts = Xy[:, 4]
            neighbor = abs(this_area / areas - 1) < 0.15

            if np.sum(neighbor) > 0:
                # 近傍の面積が存在
                y = Xy[neighbor, -1]
                floors_neighbor = floors[neighbor]
                areas_neighbor = areas[neighbor]

                nearest = np.argmin(abs(this_area - areas_neighbor))
                diff_floor = this_floor - floors_neighbor[nearest]
                if max_floor is not None and diff_floor > max_floor / 3:
                    diff_floor = int(max_floor / 3)
                y_test = y[nearest] / areas_neighbor[nearest] * this_area + diff_floor * FLOOR_CONST

            else:
                # 面積差が大きい: 回帰（unit_area, floor_countの2変数）
                if max(areas) / min(areas) >= 1.2 and max_floor is not None and not np.isnan(max_floor):
                    match_fplan = floorplans == this_floorplan
                    x_train_reg = np.column_stack([areas, floor_counts])
                    x_test_reg = np.array([[this_area, max_floor]])
                    y = Xy[:, -1]

                    if np.sum(match_fplan) > 0:
                        x_train_reg = x_train_reg[match_fplan, :]
                        areas_fplan = areas[match_fplan]
                        y = y[match_fplan]
                    else:
                        areas_fplan = areas

                    # NaN値をフィルタリング（データ数10以上で回帰）
                    valid_mask = ~np.isnan(y) & ~np.isnan(x_train_reg).any(axis=1)
                    if np.sum(valid_mask) >= 10:
                        x_train_valid = x_train_reg[valid_mask, :]
                        y_valid = y[valid_mask]
                        areas_valid = areas_fplan[valid_mask] if len(areas_fplan) == len(valid_mask) else areas_fplan

                        if y_valid[np.argmax(areas_valid)] >= y_valid[np.argmin(areas_valid)]:
                            reg = LinearRegression().fit(x_train_valid, y_valid)
                            r2_score = reg.score(x_train_valid, y_valid)

                            if r2_score >= r2_threshold:
                                if min(areas_fplan) * 0.85 <= this_area <= max(areas_fplan) * 1.15:
                                    y_test = reg.predict(x_test_reg)[0]
                                    # R² >= r2_threshold の場合のみ回帰補間として記録
                                    regression_results[int(this_id)] = y_test

                    if y_test is None and this_area >= 70 and np.sum(match_fplan) > 0:
                        nearest = np.argmin(abs(this_area - areas_fplan))
                        if 0.5 < this_area / areas_fplan[nearest] < 1.5:
                            floors_fplan = floors[match_fplan] if np.sum(match_fplan) > 0 else floors
                            diff_floor = this_floor - floors_fplan[nearest]
                            if max_floor is not None and diff_floor > max_floor / 3:
                                diff_floor = int(max_floor / 3)
                            y_test = y[nearest] / areas_fplan[nearest] * this_area + diff_floor * FLOOR_CONST

        # 補間結果を適用
        if y_test is not None:
            interpolated_results[this_id] = y_test
            interpolated_count += 1

    logger.info(f"Interpolated count: {interpolated_count}")
    logger.info(f"Regression (R² >= {r2_threshold}) count: {len(regression_results)}")

    # 結果をsubmissionに反映（補間結果のみを適用）
    result = submission.clone()

    if interpolated_results:
        # NaNでない補間結果のみをフィルタリング
        valid_interp = {k: v for k, v in interpolated_results.items() if not np.isnan(v)}
        if valid_interp:
            interp_df = pl.DataFrame({
                "id": [int(k) for k in valid_interp.keys()],
                "pred_interp": list(valid_interp.values()),
            })
            result = result.join(interp_df, on="id", how="left")
            result = result.with_columns(
                pl.when(pl.col("pred_interp").is_not_null())
                .then(pl.col("pred_interp"))
                .otherwise(pl.col("pred"))
                .alias("pred")
            ).drop("pred_interp")

    result = result.select(["id", "pred"])

    total_updated = full_match_count + interpolated_count
    logger.info(f"Total updated: {total_updated}")

    return InterpolationResult(
        submission=result,
        full_match_ids=full_match_ids,
        regression_ids={k: v for k, v in regression_results.items() if not np.isnan(v)},
    )


@app.command()
def main(
    train_csv: str = typer.Option("inputs/train.csv", help="訓練データCSVパス"),
    test_csv: str = typer.Option("inputs/test.csv", help="テストデータCSVパス"),
    submission_csv: str = typer.Option(..., help="予測結果CSVパス（ヘッダーなし: id, pred）"),
    output_csv: str | None = typer.Option(None, help="出力CSVパス（デフォルト: 入力ファイル名_interpolated.csv）"),
) -> None:
    """Internal Regression による予測値の補間"""
    # 出力パスの設定
    if output_csv is None:
        submission_path = Path(submission_csv)
        output_path = submission_path.parent / f"{submission_path.stem}_interpolated.csv"
    else:
        output_path = Path(output_csv)

    logger.info("Loading data...")
    logger.info(f"train: {train_csv}")
    logger.info(f"test: {test_csv}")
    logger.info(f"submission: {submission_csv}")

    train, test, submission = load_data(train_csv, test_csv, submission_csv)

    logger.info(f"Train shape: {train.shape}")
    logger.info(f"Test shape: {test.shape}")
    logger.info(f"Submission shape: {submission.shape}")

    interp_result = interpolate_predictions(train, test, submission)

    # 保存（ヘッダーなし）
    interp_result.submission.write_csv(output_path, include_header=False)
    logger.info(f"Saved to: {output_path}")


@app.command()
def pseudo_label(
    train_csv: str = typer.Option("inputs/train.csv", help="訓練データCSVパス"),
    test_csv: str = typer.Option("inputs/test.csv", help="テストデータCSVパス"),
    submission_csv: str = typer.Option(..., help="予測結果CSVパス（ヘッダーなし: id, pred）"),
    output_csv: str = typer.Option(..., help="出力CSVパス（擬似ラベル付きデータ）"),
    r2_threshold: float = typer.Option(0.8, help="回帰補間で使用する R² スコアの閾値"),
) -> None:
    """擬似ラベル作成: Full Match + 回帰補間で穴埋めできたレコードを train.csv と同じ形式で出力"""
    logger.info("Loading data for pseudo label generation...")
    logger.info(f"train: {train_csv}")
    logger.info(f"test: {test_csv}")
    logger.info(f"submission: {submission_csv}")
    logger.info(f"R² threshold: {r2_threshold}")

    train, test, submission = load_data(train_csv, test_csv, submission_csv)

    logger.info(f"Train shape: {train.shape}")
    logger.info(f"Test shape: {test.shape}")
    logger.info(f"Submission shape: {submission.shape}")

    # 補間処理を実行
    interp_result = interpolate_predictions(train, test, submission, r2_threshold=r2_threshold)

    # Full Match と回帰補間で埋められた ID を統合
    pseudo_label_ids: dict[int, float] = {}
    pseudo_label_ids.update(interp_result.full_match_ids)
    pseudo_label_ids.update(interp_result.regression_ids)

    logger.info(f"Full Match count: {len(interp_result.full_match_ids)}")
    logger.info(f"Regression (R² >= {r2_threshold}) count: {len(interp_result.regression_ids)}")
    logger.info(f"Total pseudo label count: {len(pseudo_label_ids)}")

    if len(pseudo_label_ids) == 0:
        logger.warning("No pseudo labels generated. Exiting.")
        return

    # test.csv から該当レコードを抽出
    pseudo_label_id_list = list(pseudo_label_ids.keys())
    test_filtered = test.filter(pl.col("id").is_in(pseudo_label_id_list))

    # money_room 列を追加（id に対応する補間値を設定）
    pseudo_label_df = pl.DataFrame({
        "id": pseudo_label_id_list,
        COL_TARGET: [pseudo_label_ids[i] for i in pseudo_label_id_list],
    })
    test_with_target = test_filtered.join(pseudo_label_df, on="id", how="left")

    # train.csv のカラム順を取得
    train_columns = train.columns

    # test.csv から id 列を削除し、train.csv と同じカラム順に並べ替え
    # test には id 列があるが train には無い
    test_with_target = test_with_target.drop("id")

    # train.csv に存在するカラムのみを選択（順序も合わせる）
    available_columns = [col for col in train_columns if col in test_with_target.columns]
    result = test_with_target.select(available_columns)

    logger.info(f"Output shape: {result.shape}")
    logger.info(f"Output columns: {result.columns}")

    # 保存
    output_path = Path(output_csv)
    result.write_csv(output_path)
    logger.info(f"Saved pseudo labels to: {output_path}")


if __name__ == "__main__":
    app()
