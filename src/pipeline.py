import os

import hydra
import joblib
import pandas as pd
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import mean_absolute_error

from src.core.utils import make_kf, result_plot, to_feature
from src.models.model_lgbm import MyLGBMModel
from src.runner import exp_env
from src.runner.runner import Runner


def build_process_blocks(cfg, whole_df):
    """YAMLからprocess_blocksを動的に生成"""
    blocks = []

    for block_cfg in cfg.features.blocks:
        columns = block_cfg.get("columns", [])

        for col in columns:
            block_or_partial = instantiate(block_cfg, column=col)

            if callable(block_or_partial) and not hasattr(block_or_partial, "transform"):
                block = block_or_partial(whole_df=whole_df)
            else:
                block = block_or_partial

            blocks.append(block)

    return blocks


# create submission
def create_submission(preds, cfg):
    sample_sub = pd.read_csv(os.path.join(cfg.paths.input, "sample_submission.csv"))
    post_preds = [0 if x < 0 else x for x in preds]
    sample_sub[cfg.target] = post_preds
    sample_sub.to_csv(os.path.join(cfg.paths.submission, f'{cfg.exp_name}.csv'), index=False)


def preprocess(input_df):
    return input_df.copy()


@hydra.main(version_base=None, config_path="../config", config_name="config")
def main(cfg: DictConfig):
    cwd = hydra.utils.get_original_cwd()

    # 環境セットアップ
    exp_env.make_env(cfg)

    train_df = pd.read_csv(cfg.train_csv)
    test_df = pd.read_csv(cfg.test_csv)

    # 前処理・異常値処理
    train = preprocess(train_df)
    test = preprocess(test_df)

    whole_df = pd.concat([train, test], axis=0)

    process_blocks = build_process_blocks(cfg, whole_df)

    # create train_x, train_y, test_x
    train_y = train["LOAN_AMOUNT"]
    train_x = to_feature(train, process_blocks, is_train=True)
    test_x = to_feature(test, process_blocks)

    # dump features
    feature_dir = os.path.join(cwd, "output", cfg.exp_name, "feature")
    os.makedirs(feature_dir, exist_ok=True)
    joblib.dump(train_x, os.path.join(feature_dir, "train_feat.pkl"))
    joblib.dump(test_x, os.path.join(feature_dir, "test_feat.pkl"))

    # set model
    model = MyLGBMModel

    # set run params (from config)
    run_params = {
        "metrics": mean_absolute_error,
        "cv": make_kf,
        "feature_select_method": cfg.run.feature_select_method,
        "feature_select_fold": cfg.run.feature_select_fold,
        "feature_select_num": cfg.run.feature_select_num,
        "folds": cfg.run.folds,
        "seeds": list(cfg.run.seeds),
    }

    # set model params (from config)
    model_params = OmegaConf.to_container(cfg.model, resolve=True)

    # fit params (from config)
    fit_params = OmegaConf.to_container(cfg.run.fit, resolve=True)

    # features
    features = {
        "train_x": train_x,
        "test_x": test_x,
        "train_y": train_y
    }

    # run model
    runner = Runner(cfg=cfg,
                    run_params=run_params,
                    model_params=model_params,
                    fit_params=fit_params,
                    model=model,
                    features=features,
                    use_mlflow=False
                    )
    runner.run_train_cv()
    runner.run_predict_cv()

    # make_submission
    create_submission(preds=runner.preds, cfg=cfg)

    # plot result
    result_plot(train_y=train_y, oof=runner.oof, cfg=cfg)


if __name__ == "__main__":
    main()
