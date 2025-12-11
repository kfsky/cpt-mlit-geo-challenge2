from abc import ABC, abstractmethod


class BaseBlock(ABC):
    def fit(self, input_df, y=None):
        return self.transform(input_df)

    @abstractmethod
    def transform(self, input_df):
        raise NotImplementedError()
