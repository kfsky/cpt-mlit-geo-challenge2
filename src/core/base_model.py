from abc import ABC, abstractmethod

from src.core.utils import Serializer


class BaseModel(ABC):
    def __init__(self, name=None, params=None, fit_params=None):
        self.name = name
        self.params = params
        self.fit_params = fit_params

        self.model = None
        self.scaler = None

    @abstractmethod
    def build_model(self, **kwargs):
        raise NotImplementedError

    def fit(self, tr_x, tr_y, val_x=None, val_y=None):
        self.model = self.build_model()
        self.model.fit(tr_x, tr_y)

    def predict(self, x):
        preds = self.model.predict(x)
        return preds

    def predict_proba(self, x):
        preds = self.model.predict_proba(x)
        return preds

    def save_model(self):
        model_name = f'{self.name}.pkl'
        Serializer.dump(self.model, model_name)

    def load_model(self):
        model_name = f'{self.name}.pkl'
        self.model = Serializer.load(model_name)
