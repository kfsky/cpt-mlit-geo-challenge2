import os
import shutil

from omegaconf import DictConfig


def make_env(cfg: DictConfig, save_src=False, copy_dirs=None):
    if copy_dirs is not None:
        try:
            _copy_dirs(cfg, copy_dirs)
        except Exception:
            print("dirs have been exist")

    dirs = [
        cfg.paths.input,
        cfg.paths.output,
        cfg.paths.submission,
        cfg.paths.feature,
        cfg.paths.notebook,
        cfg.paths.exp,
        cfg.paths.preds,
        cfg.paths.cols,
        cfg.paths.trained,
        cfg.paths.reports,
    ]

    for v in dirs:
        if not os.path.isdir(v):
            print(f'making {v}')
            os.makedirs(v)

    if save_src:
        shutil.copy(f'{cfg.exp_name}.py', cfg.paths.exp)


def _copy_dirs(cfg: DictConfig, dirs):
    exp_dir = cfg.paths.output + f'/{dirs["EXP_NAME"]}'

    if "FEATURE" in dirs["DIRS"]:
        source = os.path.join(exp_dir, "feature")
        copy_to = cfg.paths.cols
        shutil.copytree(source, copy_to)
        print(f'features dir is copied from {dirs["EXP_NAME"]}')

    if "COLS" in dirs["DIRS"]:
        source = os.path.join(exp_dir, "cols")
        copy_to = cfg.paths.cols
        shutil.copytree(source, copy_to)
        print(f"cols dir is copied from {dirs['EXP_NAME']}")

    if "PREDS" in dirs["DIRS"]:
        source = os.path.join(exp_dir, "preds")
        copy_to = cfg.paths.preds
        shutil.copytree(source, copy_to)
        print(f"preds dir is copied from {dirs['EXP_NAME']}")
