"""Lightweight feature filtering fitted using training data only."""
import pandas as pd
from sklearn.feature_selection import VarianceThreshold

class NumericFeatureFilter:
    """Remove constant columns; remembers the selected feature names."""
    def fit(self, X: pd.DataFrame):
        variances = X.var(axis=0, numeric_only=True)
        self.feature_names_ = variances[variances.fillna(0) > 0].index.tolist()
        if not self.feature_names_:
            self.feature_names_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame):
        return X.reindex(columns=self.feature_names_, fill_value=0)

    def fit_transform(self, X: pd.DataFrame):
        return self.fit(X).transform(X)
