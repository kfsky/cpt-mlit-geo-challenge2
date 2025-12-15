from lightgbm import LGBMClassifier, LGBMModel, early_stopping, log_evaluation

from src.core.base_model import BaseModel


class MyLGBMModel(BaseModel):
    def build_model(self):
        model = LGBMModel(**self.params)
        return model

    def fit(self, tr_x, tr_y, va_x=None, va_y=None):
        self.model = self.build_model()
        fit_params = self.fit_params.copy()
        callbacks = []
        if 'early_stopping_rounds' in fit_params:
            callbacks.append(early_stopping(fit_params.pop('early_stopping_rounds')))
        if 'verbose' in fit_params:
            callbacks.append(log_evaluation(fit_params.pop('verbose')))
        self.model.fit(tr_x, tr_y,
            eval_set=[[va_x, va_y]],
            callbacks=callbacks if callbacks else None,
            **fit_params
        )


class MyLGBMClassifier(BaseModel):
    def build_model(self):
        model = LGBMClassifier(**self.params)
        return model

    def fit(self, tr_x, tr_y, va_x=None, va_y=None):
        self.model = self.build_model()
        fit_params = self.fit_params.copy()
        callbacks = []
        if 'early_stopping_rounds' in fit_params:
            callbacks.append(early_stopping(fit_params.pop('early_stopping_rounds')))
        if 'verbose' in fit_params:
            callbacks.append(log_evaluation(fit_params.pop('verbose')))
        self.model.fit(tr_x, tr_y,
            eval_set=[[va_x, va_y]],
            callbacks=callbacks if callbacks else None,
            **fit_params
        )
