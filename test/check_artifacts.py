import os
import numpy as np
import pandas as pd
import joblib
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import QuantileTransformer
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA

# --- CLASS DEFINITIONS REQUIRED FOR UNPICKLING ---
class QuantPreProcessor(BaseEstimator, TransformerMixin):
    def __init__(self, continuous_cols, binary_cols):
        self.cont_cols = continuous_cols
        self.bin_cols = binary_cols
        self.clip_lower_ = {}
        self.clip_upper_ = {}
        self.imputer_ = None
        self.pt_ = None

    def fit(self, X, y=None):
        for c in self.cont_cols:
            self.clip_lower_[c] = X[c].quantile(0.01)
            self.clip_upper_[c] = X[c].quantile(0.99)
        self.imputer_ = SimpleImputer(strategy='median')
        self.imputer_.fit(X)
        X_imp = self.imputer_.transform(X)
        self.pt_ = QuantileTransformer(output_distribution='normal', random_state=42)
        self.pt_.fit(X_imp)
        return self

    def transform(self, X):
        X_out = X.copy()
        for c in self.cont_cols:
            if c in self.clip_lower_:
                X_out[c] = X_out[c].clip(lower=self.clip_lower_[c], upper=self.clip_upper_[c])
        X_np = self.imputer_.transform(X_out)
        X_np = self.pt_.transform(X_np)
        return pd.DataFrame(X_np, columns=X.columns, index=X.index)

class RobustFactorExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, groups):
        self.groups = groups
        self.pcas_ = {}
        self.signs_ = {}
        self.valid_cols_ = {}

    def fit(self, X, y=None):
        for name, cols in self.groups.items():
            available_cols = [c for c in cols if c in X.columns]
            if len(available_cols) < 2: continue
            clean = [c for c in available_cols if X[c].round(5).value_counts(normalize=True).iloc[0] < 0.90]
            if len(clean) < 2: continue
            self.valid_cols_[name] = clean
            pca = PCA(n_components=1, random_state=42)
            pca.fit(X[clean])
            self.pcas_[name] = pca
            loadings = pca.components_[0]
            leader_idx = np.argmax(np.abs(loadings))
            self.signs_[name] = np.sign(loadings[leader_idx])
        return self

    def transform(self, X):
        X_out = pd.DataFrame(index=X.index)
        for name, _ in self.groups.items():
            if name in self.pcas_:
                cols = self.valid_cols_[name]
                if all(c in X.columns for c in cols):
                    pc1 = self.pcas_[name].transform(X[cols]).flatten()
                    X_out[f'F_{name}'] = pc1 * self.signs_[name]
        return X_out

# Load and check artifacts
a = joblib.load('hull_strategy_artifacts.joblib')
print('='*60)
print('ARTIFACT KEYS:', list(a.keys()))
print('='*60)
print('COLS_SURV count:', len(a['cols_surv']))
print('COLS_MODEL count:', len(a['interactions_cols']))
print('Alpha:', a['alpha'])
print('Returns seed len:', len(a.get('returns_seed', [])))
print('Shadow seed len:', len(a.get('shadow_seed', [])))
print('Model type:', type(a['model']).__name__)
print('='*60)
print('COLS_SURV:', a['cols_surv'])
print('='*60)
print('COLS_MODEL:', a['interactions_cols'])
print('='*60)

# Check factor engine groups
print('Factor engine groups:', list(a['factor_engine'].groups.keys()))
print('Factor engine valid_cols:', list(a['factor_engine'].valid_cols_.keys()))
print('='*60)

# Check preprocessor
print('Preprocessor cont_cols:', len(a['preprocessor'].cont_cols))
print('='*60)
