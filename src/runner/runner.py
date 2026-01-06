import gc
import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import wandb
from loguru import logger
from omegaconf import DictConfig
from sklearn import inspection
from sklearn.metrics import make_scorer

from src.core.utils import Serializer


class Runner:
    def __init__(self, cfg: DictConfig, run_params, model_params, fit_params, model, features, use_wandb=False):
        """
        :param cfg: Hydra DictConfig
        :param run_params: {"metrics": optimized_f1,
                            "cv": make_skf,
                            "feature_select_method": "tree_importance",
                            "feature_select_fold": 5,
                            "feature_select_num": None,
                            "folds": 5,
                            "seeds": [0]}
        :param model_params: {"n_estimators": 100,
                                "objective": 'binary',
                                "learning_rate": 0.01,
                                "num_leaves": 31,
                                "random_state": 2021,
                                "n_jobs": -1,
                                "importance_type": "gain",
                                'colsample_bytree': .5,
                                "reg_lambda": 5}
        :param fit_params: {"early_stopping_rounds":10, "verbose":1}
        :param model: Wrapper Model class
        :param features: {"train_x":train_x, "train_y":train_y, "test_x":test_x}
        """

        self.run_params = run_params
        self.model_params = model_params
        self.fit_params = fit_params
        self.model = model
        self.features = features
        self.cfg = cfg
        self.exp_name = cfg.exp_name
        self.run_name = cfg.run_name
        self.exp_run_name = cfg.exp_name + cfg.run_name
        self.folds = self.run_params["folds"]
        self.cv = self.run_params["cv"]
        self.metrics = run_params["metrics"]
        self.seeds = run_params["seeds"] if run_params["seeds"] is not None else [71]
        self.groups = run_params.get("groups", None)
        self.n_original_train = run_params.get("n_original_train", None)
        self.oof = None
        self.preds = None
        self.use_wandb = use_wandb
        self._target_norm_by = cfg.get("target_normalize_by", None)
        self._house_area_train = features.get("house_area_train", None)

        # save log
        logger.info(f'exp_name : {cfg.exp_name}')
        logger.info(f'metrics : {run_params["metrics"].__name__}')
        logger.info(f'cv : {run_params["cv"].__name__}')
        logger.info(f'model :  {model.__name__}')
        logger.info(f"feature select method : {run_params['feature_select_method']}")
        logger.info(f"feature select fold : {run_params['feature_select_fold']}")
        logger.info(f"feature select num : {run_params['feature_select_num']}")
        logger.info(f"folds: {run_params['folds']}")
        logger.info(f"seeds : {run_params['seeds']}")
        logger.info(f"model params : {model_params}")
        logger.info(f"fit params: {fit_params}")

        # save wandb
        if self.use_wandb:
            wandb.init(
                project="cpt-mlit-geo-challenge2",
                name=cfg.exp_name,
                config={
                    "model_name": model.__name__,
                    "metrics": run_params['metrics'].__name__,
                    "cv": run_params['cv'].__name__,
                    "model_params": model_params,
                    "fit_params": fit_params,
                }
            )

    def build_model(self, seed, i_fold):
        model_name = f'{self.cfg.paths.trained}/SEED{seed}_FOLD{i_fold}{self.run_name}'

        # copy params per build to avoid cross-seed mutation
        params = dict(self.model_params)

        # set common seed keys if present
        if "random_state" in params:
            params["random_state"] = seed
        if "random_seed" in params:
            params["random_seed"] = seed
        if "seed" in params:
            params["seed"] = seed

        # LightGBM specific optional seeds if provided
        for k in ("feature_fraction_seed", "bagging_seed", "data_random_seed"):
            if k in params:
                params[k] = seed

        # If not provided, try to set a sensible default by model type
        model_name_cls = self.model.__name__.lower()
        if "cat" in model_name_cls and "random_seed" not in params:
            params["random_seed"] = seed
        if "lgbm" in model_name_cls and "random_state" not in params:
            params["random_state"] = seed

        model = self.model(name=model_name, params=params, fit_params=self.fit_params)
        return model

    # get_score
    def get_score(self, y_true, y_pred):
        if self.metrics is not None:
            score = self.metrics(y_true, y_pred)
        else:
            raise NotImplementedError
        return score

    def _inverse_transform_target(self, y, indices=None, use_original_only=False):
        """目的変数を元スケールに逆変換（面積正規化時はhouse_areaを掛け戻す）

        Args:
            y: 予測値または目的変数
            indices: 使用するインデックス
            use_original_only: Trueの場合、元のtrain行のみのhouse_areaを使用
        """
        z = np.expm1(y)
        if self._target_norm_by == "house_area":
            if self._house_area_train is None:
                raise ValueError("house_area_train is required for target normalization")

            house_area = self._house_area_train
            # Pseudo-label時: 元のtrain行のhouse_areaのみ使用
            if use_original_only and self.n_original_train is not None:
                house_area = house_area[:self.n_original_train]

            if indices is None:
                ha = house_area.to_numpy()
            else:
                ha = house_area[indices].to_numpy()
            z = z * ha
        return z

    # foldごとの学習を行う関数>>だからidxを返り値に入れている
    def train_fold(self, seed, i_fold):
        """
        :param seed: seed
        :param i_fold: set n_fold (default=5)
        """

        train_x = self.load_x_train()
        train_y = self.load_y_train()
        tr_idx, va_idx = self.load_index_fold(seed, i_fold)
        tr_x, tr_y = train_x[tr_idx].to_pandas(), train_y.to_numpy()[tr_idx]
        va_x, va_y = train_x[va_idx].to_pandas(), train_y.to_numpy()[va_idx]

        model = self.build_model(seed, i_fold)
        model.fit(tr_x, tr_y, va_x, va_y)

        va_pred = model.predict(va_x)
        score = self.get_score(
            self._inverse_transform_target(va_y, va_idx),
            self._inverse_transform_target(va_pred, va_idx)
        )
        logger.info(f"{self.exp_run_name} - SEED:{seed}, FOLD:{i_fold} >>> {score:.4f}")

        if self.use_wandb:
            wandb.log({f'seed{seed}-fold{i_fold}': score})

        return model, va_idx, va_pred, score

    # fold全体の学習関数
    def run_train_cv(self):
        logger.info(f'{self.exp_run_name} ======= start training cv 🚀 =======')
        train_y = self.load_y_train()  # y_true

        # Pseudo-label対応: スコア計算は元のtrain行のみで行う
        n_original = self.n_original_train
        if n_original is not None and n_original < len(train_y):
            train_y_for_score = train_y[:n_original]
            logger.info(f"Pseudo-label mode: scoring on {n_original} original train rows")
        else:
            train_y_for_score = train_y

        preds_seeds = []
        for seed in self.seeds:
            preds = []
            va_idxes = []
            scores = []

            for i_fold in range(self.folds):
                model, va_idx, va_pred, score = self.train_fold(seed, i_fold)
                model.save_model()
                va_idxes.append(va_idx)
                scores.append(score)
                preds.append(va_pred)

                del model
                gc.collect()

            va_idxes = np.concatenate(va_idxes)
            order = np.argsort(va_idxes)
            preds = np.concatenate(preds, axis=0)
            preds = preds[order]
            preds_seeds.append(preds)
            use_orig = n_original is not None and n_original < len(train_y)
            score = self.get_score(
                self._inverse_transform_target(train_y_for_score.to_numpy(), use_original_only=use_orig),
                self._inverse_transform_target(preds, use_original_only=use_orig)
            )
            logger.info(f'{self.exp_run_name} = SEED:{seed} - score: {score:.4f}')

        oof = np.median(preds_seeds, axis=0)  # maeなので変更
        use_orig = n_original is not None and n_original < len(train_y)
        score = self.get_score(
            self._inverse_transform_target(train_y_for_score.to_numpy(), use_original_only=use_orig),
            self._inverse_transform_target(oof, use_original_only=use_orig)
        )
        Serializer.dump(oof, f'{self.cfg.paths.preds}/oof{self.run_name}.pkl')
        logger.info(f'{self.exp_run_name} - end training cv - score: {score:.4f}')

        if self.use_wandb:
            wandb.log({'overall_score': score})
            wandb.finish()

        self.oof = oof

    # 予測
    def run_predict_cv(self) -> None:
        logger.info(f"{self.exp_run_name} =======  Start prediction cv 🚀 =======")
        test_x = self.load_x_test()

        preds_seeds = []
        for seed in self.seeds:
            preds = []
            for i_fold in range(self.folds):
                logger.info(f'{self.exp_run_name} >>> SEED:{seed}, FOLD:{i_fold}')
                model = self.build_model(seed, i_fold)
                model.load_model()
                pred = model.predict(test_x.to_pandas())
                preds.append(pred)
            preds = np.median(preds, axis=0)  # maeなので変更
            preds_seeds.append(preds)

        preds = np.median(preds_seeds, axis=0)  # maeなので変更
        Serializer.dump(preds, f'{self.cfg.paths.preds}/preds{self.run_name}.pkl')
        logger.info(f'{self.exp_run_name} =======  Complete prediction cv 🎉 ======= ')
        self.preds = preds

    def load_index_fold(self, seed, i_fold):
        train_y = self.load_y_train()
        train_x = self.load_x_train()

        # Pseudo-label対応: 元のtrain行のみでCV分割を行う
        n_original = self.n_original_train
        if n_original is not None and n_original < len(train_x):
            # 元のtrain行のみでGroupKFold分割
            original_x = train_x[:n_original]
            original_y = train_y[:n_original]
            original_groups = self.groups[:n_original] if self.groups is not None else None

            if original_groups is not None:
                fold = self.cv(original_x, original_y, self.folds, original_groups, seed)
            else:
                fold = self.cv(original_x, original_y, self.folds, seed)

            tr_idx, va_idx = fold[i_fold]

            # pseudo行のインデックス（n_original以降）を全てtrainに追加
            pseudo_idx = np.arange(n_original, len(train_x))
            tr_idx = np.concatenate([tr_idx, pseudo_idx])

            return tr_idx, va_idx
        else:
            # 通常のCV分割（pseudo-labelなし）
            if self.groups is not None:
                fold = self.cv(train_x, train_y, self.folds, self.groups, seed)
            else:
                fold = self.cv(train_x, train_y, self.folds, seed)
            return fold[i_fold]

    def load_x_train(self) -> pl.DataFrame:
        file_path = os.path.join(self.cfg.paths.cols, f"cols{self.run_name}.pkl")
        if os.path.isfile(file_path):
            cols = Serializer.load(file_path)
        else:
            cols = self.get_features_name()
            Serializer.dump(cols, file_path)
        num = self.run_params["feature_select_num"]
        num = num if num is not None else len(cols)
        cols = cols[:num]
        return self.features["train_x"].select(cols)

    def load_y_train(self) -> pl.Series:
        return self.features["train_y"]

    def load_x_test(self) -> pl.DataFrame:
        file_path = os.path.join(self.cfg.paths.cols, f"cols{self.run_name}.pkl")
        if os.path.isfile(file_path):
            cols = Serializer.load(file_path)
        else:
            cols = self.get_features_name()
            Serializer.dump(cols, file_path)
        num = self.run_params["feature_select_num"]
        num = num if num is not None else len(cols)
        cols = cols[:num]
        return self.features["test_x"].select(cols)

    def get_features_name(self):
        if self.run_params["feature_select_method"] is None:
            train_x = self.features["train_x"]
            cols = train_x.columns
        elif self.run_params["feature_select_method"] == "tree_importance":
            imp_df = self.tree_importance()
            cols = imp_df["column"].to_list()

        elif self.run_params["feature_select_method"] == "permutation_importance":
            imp_df = self.permutation_importance()
            cols = imp_df["column"].to_list()  # get selected col names

        else:
            raise NotImplementedError

        return cols

    def tree_importance(self) -> pl.DataFrame:
        """
        get GBDT feature importance
        :return: importance df
        """
        name = "tree_importance"
        train_x = self.features["train_x"]
        train_y = self.features["train_y"]

        feature_importance_dfs = []
        if self.groups is not None:
            fold_idx = self.cv(train_x, train_y, self.run_params["feature_select_fold"], self.groups)
        else:
            fold_idx = self.cv(train_x, train_y, self.run_params["feature_select_fold"])
        for i, (tr_idx, va_idx) in enumerate(fold_idx):
            print(f"fold {i} >>>>>")
            tr_x, va_x = train_x[tr_idx].to_pandas(), train_x[va_idx].to_pandas()
            tr_y, va_y = train_y.to_numpy()[tr_idx], train_y.to_numpy()[va_idx]

            model = self.build_model(seed=2021, i_fold=i)
            model.fit(tr_x, tr_y, va_x, va_y)

            _df = pl.DataFrame({
                'feature_importance': model.model.feature_importances_,
                'column': train_x.columns,
                'fold': [i + 1] * len(train_x.columns)
            })
            feature_importance_dfs.append(_df)

            del model, tr_x, va_x, tr_y, va_y
            gc.collect()

        feature_importance_df = pl.concat(feature_importance_dfs)
        imp_df = self._get_importance_df(feature_importance_df, name)
        return imp_df

    def permutation_importance(self) -> pl.DataFrame:
        """
        get permutation importance
        :return: importance df
        """
        name = "permutation_importance"
        get_score = make_scorer(self.metrics)
        train_x = self.features["train_x"]
        train_y = self.features["train_y"]
        feature_importance_dfs = []
        if self.groups is not None:
            fold_idx = self.cv(train_x, train_y, self.run_params["feature_select_fold"], self.groups)
        else:
            fold_idx = self.cv(train_x, train_y, self.run_params["feature_select_fold"])
        for i, (tr_idx, va_idx) in enumerate(fold_idx):
            print(f"fold {i} >>>>>")
            tr_x, va_x = train_x[tr_idx].to_pandas(), train_x[va_idx].to_pandas()
            tr_y, va_y = train_y.to_numpy()[tr_idx], train_y.to_numpy()[va_idx]

            model = self.build_model(seed=2021, i_fold=i)
            model.fit(tr_x, tr_y, va_x, va_y)

            result = inspection.permutation_importance(
                estimator=model.model,
                X=va_x, y=va_y,
                scoring=get_score,
                n_repeats=5,
                n_jobs=-1,
                random_state=2021
            )
            _df = pl.DataFrame({
                'feature_importance': result["importances_mean"],
                'column': train_x.columns,
                'fold': [i + 1] * len(train_x.columns)
            })
            feature_importance_dfs.append(_df)

            del model, tr_x, va_x, tr_y, va_y, result
            gc.collect()

        feature_importance_df = pl.concat(feature_importance_dfs)
        imp_df = self._get_importance_df(feature_importance_df, name)
        return imp_df

    def _get_importance_df(self, feature_importance_df: pl.DataFrame, name: str) -> pl.DataFrame:
        # Get top 50 columns by sum of feature_importance
        order_df = feature_importance_df.group_by('column').agg(
            pl.col('feature_importance').sum()
        ).sort('feature_importance', descending=True).head(50)
        order = order_df['column'].to_list()

        # Convert to pandas for seaborn plotting
        plot_df = feature_importance_df.to_pandas()
        fig, ax = plt.subplots(figsize=(12, max(4, len(order) * .2)))
        sns.boxenplot(
            data=plot_df,
            y='column',
            x='feature_importance',
            order=order,
            ax=ax,
            hue='column',
            palette='viridis',
            legend=False
        )
        ax.grid()
        ax.set_title(name)
        fig.tight_layout()

        # Calculate mean importance and filter
        imp_df = feature_importance_df.group_by("column").agg(
            pl.col("feature_importance").mean()
        ).sort("feature_importance", descending=True).filter(
            pl.col("feature_importance") > 0
        )

        os.makedirs(self.cfg.paths.reports, exist_ok=True)
        fig.savefig(os.path.join(self.cfg.paths.reports, f'{name}{self.run_name}_fig.png'), dpi=120)  # save figure
        imp_df.write_csv(os.path.join(self.cfg.paths.reports, f'{name}{self.run_name}_df.csv'))  # save df
        return imp_df
