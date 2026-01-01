import numpy as np
import polars as pl
from loguru import logger
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.model_selection import GroupKFold, cross_val_score


def stratified_stacking(
    train_stacked: np.ndarray,
    test_stacked: np.ndarray,
    train_y: pl.Series,
    train_groups: pl.Series,
    test_groups: pl.Series,
    cv_groups: pl.Series,
    alpha: float = 10.0,
    r2_threshold: float = 0.5,
    min_group_size: int = 10,
    use_cv: bool = True,
    max_cv_splits: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """グループ別Ridge回帰による層化スタッキング

    Args:
        train_stacked: OOF予測値 [n_train, n_models]
        test_stacked: テスト予測値 [n_test, n_models]
        train_y: 訓練データの目的変数
        train_groups: 訓練データのグループラベル
        test_groups: テストデータのグループラベル
        alpha: Ridge回帰の正則化パラメータ
        r2_threshold: 予測更新のR²閾値
        min_group_size: グループの最小サンプル数
        use_cv: CVでR²を計算するか
        max_cv_splits: CVの分割数
        random_state: CVのシャッフル用乱数シード

    Returns:
        train_preds: 層化スタッキング後の訓練予測値 [n_train]
        test_preds: 層化スタッキング後のテスト予測値 [n_test]
    """
    # 1. 平均予測値を計算
    train_avg = train_stacked.mean(axis=1)
    test_avg = test_stacked.mean(axis=1)

    logger.info(
        f"Averaging (train): mean={train_avg.mean():.4f}, std={train_avg.std():.4f}, "
        f"min={train_avg.min():.4f}, max={train_avg.max():.4f}"
    )
    logger.info(
        f"Averaging (test): mean={test_avg.mean():.4f}, std={test_avg.std():.4f}, "
        f"min={test_avg.min():.4f}, max={test_avg.max():.4f}"
    )

    # 単純平均のMAPEを計算（log1pスケールからexpm1で戻して計算）
    avg_mape = mean_absolute_percentage_error(np.expm1(train_y.to_numpy()), np.expm1(train_avg))
    logger.info(f"Averaging OOF MAPE: {avg_mape:.4f}")

    # 2. 出力配列を初期化（デフォルトは平均値）
    train_preds = train_avg.copy()
    test_preds = test_avg.copy()

    # 3. numpy配列に変換
    y = train_y.to_numpy()
    g_train = train_groups.to_numpy()
    g_test = test_groups.to_numpy()
    cv_groups_np = cv_groups.to_numpy()

    unique_groups = np.unique(g_train)
    updated: list[str] = []
    skipped: list[str] = []

    logger.info(
        f"Stratified Stacking: alpha={alpha}, r2_threshold={r2_threshold}, "
        f"min_group_size={min_group_size}, use_cv={use_cv}"
    )
    logger.info(f"Total unique groups: {len(unique_groups)}")

    for group in unique_groups:
        train_mask = g_train == group
        test_mask = g_test == group
        n_tr = int(train_mask.sum())
        n_te = int(test_mask.sum())

        # サンプル数チェック
        if n_tr < min_group_size:
            logger.info(
                f"Group '{group}': n_train={n_tr}, n_test={n_te}, "
                f"status=skipped (insufficient samples < {min_group_size})"
            )
            skipped.append(str(group))
            continue

        X_tr = train_stacked[train_mask]
        y_tr = y[train_mask]
        X_te = test_stacked[test_mask] if test_mask.any() else None

        # constant target -> skip
        if np.var(y_tr) < 1e-10:
            logger.info(
                f"Group '{group}': n_train={n_tr}, n_test={n_te}, "
                "status=skipped (constant target)"
            )
            skipped.append(str(group))
            continue

        model = Ridge(alpha=alpha, fit_intercept=True)

        # R²スコアを計算（GroupKFoldでbuilding_idをグループ化）
        if use_cv and n_tr >= max_cv_splits:
            cv_g = cv_groups_np[train_mask]
            n_unique_cv_groups = len(np.unique(cv_g))
            n_splits = min(max_cv_splits, n_unique_cv_groups)
            if n_splits >= 2:
                cv = GroupKFold(n_splits=n_splits)
                cv_scores = cross_val_score(model, X_tr, y_tr, groups=cv_g, scoring="r2", cv=cv)
                score = float(np.median(cv_scores))
            else:
                model.fit(X_tr, y_tr)
                score = float(model.score(X_tr, y_tr))
        else:
            model.fit(X_tr, y_tr)
            score = float(model.score(X_tr, y_tr))

        if score > r2_threshold:
            if use_cv:
                model.fit(X_tr, y_tr)
            train_preds[train_mask] = model.predict(X_tr)
            if X_te is not None:
                test_preds[test_mask] = model.predict(X_te)
            updated.append(str(group))
            logger.info(
                f"Group '{group}': n_train={n_tr}, n_test={n_te}, "
                f"R²={score:.4f}, status=updated"
            )
            logger.debug(
                f"  -> intercept={model.intercept_:.4f}, "
                f"coefs={[f'{c:.4f}' for c in model.coef_]}"
            )
        else:
            skipped.append(str(group))
            logger.info(
                f"Group '{group}': n_train={n_tr}, n_test={n_te}, "
                f"R²={score:.4f}, status=skipped (R² below threshold)"
            )

    logger.info(f"Stratified Stacking: updated={len(updated)}, skipped={len(skipped)}")

    # 最終OOFスコアを計算
    mape = mean_absolute_percentage_error(np.expm1(y), np.expm1(train_preds))
    logger.info(f"Stratified Stacking OOF MAPE: {mape:.4f}")

    # 高額物件の補正: 1.5e7以上なら1.1倍
    threshold = 1.9e8
    multiplier = 0.9
    train_preds_orig = np.expm1(train_preds)
    test_preds_orig = np.expm1(test_preds)

    train_high_mask = train_preds_orig >= threshold
    test_high_mask = test_preds_orig >= threshold

    train_preds_orig[train_high_mask] *= multiplier
    test_preds_orig[test_high_mask] *= multiplier

    # 補正後のMAPEを計算
    mape_adjusted = mean_absolute_percentage_error(np.expm1(y), train_preds_orig)
    logger.info(
        f"High-value adjustment (>={threshold:.0e}, x{multiplier}): "
        f"train={train_high_mask.sum()}, test={test_high_mask.sum()}, MAPE={mape_adjusted:.4f}"
    )

    # log1pスケールに戻す
    train_preds = np.log1p(train_preds_orig)
    test_preds = np.log1p(test_preds_orig)

    return train_preds, test_preds
