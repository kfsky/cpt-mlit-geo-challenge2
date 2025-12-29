import os
from typing import Dict, List, Optional

import numpy as np
import polars as pl
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.model_selection import KFold

from src.core.utils import Serializer
from src.models.model_ridge import MyRidgeModel


class GroupedStackingRunner:
    """
    グループ別Ridge回帰によるスタッキングランナー。
    group_columnがnullの場合は全データで単一モデルを使用。
    """

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.exp_name = cfg.exp_name
        self.group_column = cfg.get("group_column", None)
        self.use_grouping = self.group_column is not None
        self.folds = cfg.cv.folds
        self.seeds = list(cfg.cv.seeds)
        self.ridge_params = OmegaConf.to_container(cfg.ridge, resolve=True)
        self.fallback_strategy = cfg.get("fallback_strategy", "global")

        # グループごとのモデル
        self.group_models: Dict[str, List[MyRidgeModel]] = {}
        self.global_models: List[MyRidgeModel] = []  # グローバルCV用
        self.global_model: Optional[MyRidgeModel] = None

        # 結果
        self.oof: Optional[np.ndarray] = None
        self.preds: Optional[np.ndarray] = None

    def run_train_cv(
        self,
        stacked_features: pl.DataFrame,
        train_y: pl.Series,
        groups: Optional[pl.Series] = None,
    ) -> None:
        """
        Ridge回帰をCVで訓練する。

        Args:
            stacked_features: OOF特徴量DataFrame
            train_y: 目的変数 (log1pスケール)
            groups: グループカラム値（Noneの場合はグローバルモデルのみ）
        """
        train_x = stacked_features.to_numpy()
        train_y_np = train_y.to_numpy()

        if not self.use_grouping or groups is None:
            self._run_global_cv(train_x, train_y_np)
        else:
            self._run_grouped_cv(train_x, train_y_np, groups.to_numpy())

    def _run_global_cv(
        self, train_x: np.ndarray, train_y: np.ndarray
    ) -> None:
        """全データで単一のRidgeモデルをCV訓練する。"""
        logger.info("Starting global stacking training (no grouping)...")

        oof = np.zeros(len(train_y))

        for seed in self.seeds:
            logger.info(f"Training with seed {seed}")
            kf = KFold(n_splits=self.folds, shuffle=True, random_state=seed)

            for i_fold, (tr_idx, va_idx) in enumerate(kf.split(train_x)):
                tr_x, tr_y = train_x[tr_idx], train_y[tr_idx]
                va_x = train_x[va_idx]

                model_name = os.path.join(
                    self.cfg.paths.trained,
                    f"SEED{seed}_FOLD{i_fold}_GLOBAL",
                )
                model = MyRidgeModel(
                    name=model_name,
                    params=self.ridge_params,
                    fit_params={},
                )
                model.fit(tr_x, tr_y)
                model.save_model()

                oof[va_idx] = model.predict(va_x)
                self.global_models.append(model)

        # OOFを保存
        run_name = f"_{self.cfg.target}"
        oof_path = os.path.join(self.cfg.paths.preds, f"oof{run_name}.pkl")
        Serializer.dump(oof, oof_path)
        logger.info(f"OOF saved to: {oof_path}")

        # スコアを計算
        score = mean_absolute_percentage_error(np.expm1(train_y), np.expm1(oof))
        logger.info(f"Stacking OOF Score (MAPE): {score:.4f}")

        self.oof = oof

    def _run_grouped_cv(
        self, train_x: np.ndarray, train_y: np.ndarray, groups: np.ndarray
    ) -> None:
        """グループ別Ridge回帰をCV訓練する。"""
        logger.info("Starting grouped stacking training...")

        unique_groups = np.unique(groups)
        logger.info(f"Found {len(unique_groups)} unique groups")

        oof = np.zeros(len(train_y))

        for seed in self.seeds:
            logger.info(f"Training with seed {seed}")
            kf = KFold(n_splits=self.folds, shuffle=True, random_state=seed)

            # グローバルモデルを訓練（フォールバック用）
            self._train_global_model(train_x, train_y, seed)

            # グループごとにモデルを訓練
            for group_val in unique_groups:
                group_mask = groups == group_val
                group_x = train_x[group_mask]
                group_y = train_y[group_mask]
                group_indices = np.where(group_mask)[0]

                if len(group_x) < self.folds:
                    # サンプル数が少ない場合はグローバルモデルを使用
                    logger.warning(
                        f"Group {group_val} has only {len(group_x)} samples, "
                        f"using global model"
                    )
                    oof[group_indices] = self.global_model.predict(group_x)
                    continue

                # グループ内CV
                fold_preds = []
                fold_indices = []

                for i_fold, (tr_idx, va_idx) in enumerate(kf.split(group_x)):
                    tr_x, tr_y = group_x[tr_idx], group_y[tr_idx]
                    va_x = group_x[va_idx]

                    model_name = os.path.join(
                        self.cfg.paths.trained,
                        f"SEED{seed}_FOLD{i_fold}_GROUP{group_val}",
                    )
                    model = MyRidgeModel(
                        name=model_name,
                        params=self.ridge_params,
                        fit_params={},
                    )
                    model.fit(tr_x, tr_y)
                    model.save_model()

                    va_pred = model.predict(va_x)
                    fold_preds.append(va_pred)
                    fold_indices.append(va_idx)

                    if group_val not in self.group_models:
                        self.group_models[group_val] = []
                    self.group_models[group_val].append(model)

                # グループのOOFを再構成
                order = np.argsort(np.concatenate(fold_indices))
                group_oof = np.concatenate(fold_preds)[order]
                oof[group_indices] = group_oof

        # OOFを保存
        run_name = f"_{self.cfg.target}"
        oof_path = os.path.join(self.cfg.paths.preds, f"oof{run_name}.pkl")
        Serializer.dump(oof, oof_path)
        logger.info(f"OOF saved to: {oof_path}")

        # スコアを計算
        score = mean_absolute_percentage_error(np.expm1(train_y), np.expm1(oof))
        logger.info(f"Stacking OOF Score (MAPE): {score:.4f}")

        self.oof = oof

    def _train_global_model(
        self, train_x: np.ndarray, train_y: np.ndarray, seed: int
    ) -> None:
        """グローバルモデルを訓練する（フォールバック用）。"""
        model_name = os.path.join(self.cfg.paths.trained, f"SEED{seed}_GLOBAL")
        self.global_model = MyRidgeModel(
            name=model_name,
            params=self.ridge_params,
            fit_params={},
        )
        self.global_model.fit(train_x, train_y)
        self.global_model.save_model()
        logger.info(f"Global model trained and saved: {model_name}")

    def run_predict(
        self,
        stacked_features: pl.DataFrame,
        groups: Optional[pl.Series] = None,
        train_groups: Optional[np.ndarray] = None,
    ) -> None:
        """
        訓練済みモデルで予測を生成する。

        Args:
            stacked_features: テスト特徴量DataFrame
            groups: テストデータのグループカラム値（Noneの場合はグローバル予測）
            train_groups: 訓練時に見たユニークグループ
        """
        test_x = stacked_features.to_numpy()

        if not self.use_grouping or groups is None:
            self._run_global_predict(test_x)
        else:
            self._run_grouped_predict(test_x, groups.to_numpy())

    def _run_global_predict(self, test_x: np.ndarray) -> None:
        """グローバルモデルで予測する。"""
        logger.info("Starting global stacking prediction...")

        # 全モデルの平均を取る
        all_preds = []
        for model in self.global_models:
            all_preds.append(model.predict(test_x))
        preds = np.mean(all_preds, axis=0)

        # 予測を保存
        run_name = f"_{self.cfg.target}"
        preds_path = os.path.join(self.cfg.paths.preds, f"preds{run_name}.pkl")
        Serializer.dump(preds, preds_path)
        logger.info(f"Predictions saved to: {preds_path}")

        self.preds = preds

    def _run_grouped_predict(self, test_x: np.ndarray, groups: np.ndarray) -> None:
        """グループ別モデルで予測する。"""
        logger.info("Starting grouped stacking prediction...")

        preds = np.zeros(len(test_x))

        for group_val in np.unique(groups):
            group_mask = groups == group_val
            group_x = test_x[group_mask]
            group_indices = np.where(group_mask)[0]

            if group_val in self.group_models:
                # グループモデルを使用（フォールド平均）
                group_preds = []
                for model in self.group_models[group_val]:
                    group_preds.append(model.predict(group_x))
                preds[group_indices] = np.mean(group_preds, axis=0)
            else:
                # 未知グループへのフォールバック
                logger.warning(
                    f"Group {group_val} not seen in training, "
                    f"using {self.fallback_strategy} strategy"
                )
                if self.fallback_strategy == "global":
                    preds[group_indices] = self.global_model.predict(group_x)
                else:
                    # nearest戦略（将来の拡張用）
                    preds[group_indices] = self.global_model.predict(group_x)

        # 予測を保存
        run_name = f"_{self.cfg.target}"
        preds_path = os.path.join(self.cfg.paths.preds, f"preds{run_name}.pkl")
        Serializer.dump(preds, preds_path)
        logger.info(f"Predictions saved to: {preds_path}")

        self.preds = preds
