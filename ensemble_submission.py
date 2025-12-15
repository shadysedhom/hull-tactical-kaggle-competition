import os
import gc
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import catboost as cbt
import kaggle_evaluation.default_inference_server

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import QuantileTransformer
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from scipy.optimize import minimize_scalar

# Suppress warnings
warnings.filterwarnings('ignore')

# ===============================================
#    --- CONFIGURATION & HYPERPARAMETERS ---
# ===============================================

# --- Risk Management ---
SLOW_SPAN = 30       
FAST_SPAN = 3        
TARGET_VOL = 0.17    
MAX_LEVERAGE = 10.0  
HURDLE_WINDOW = 60   
HURDLE_PCT = 0.20    

# --- Ensemble Weights ---
# 50% Linear (Trend/Stability) + 50% Non-Linear (Alpha/Agility)
W_RIDGE = 0.50
W_LGBM  = 0.15
W_XGB   = 0.15
W_CBT   = 0.20

# --- Safety Caps ---
# STRATEGY IMPROVEMENT: Clamp Tree predictions. 
# Trees can hallucinate extreme values on unseen data. 
# We clip raw return forecasts to +/- 5% daily to prevent "Black Swan" overfitting.
TREE_CLIP = 0.05 

# --- Feature List (Ridge Only) ---
RIDGE_FEATURES = [
    'Int_Fed_Model', 'Int_Behavioral_Gap', 'Int_Val_Mom', 'Int_Macro_Fair_Val',
    'D8', 'D1', 'D4', 'E6', 'I5', 'M2', 'M8', 'M10', 'M17', 'I8',
    'Int_Irrational_Exuberance', 'Int_Confirmed_Fed', 'Int_Liquidity'
]

# ===============================================
#         --- PREPROCESSING PIPELINE ---
# ===============================================

class QuantPreProcessor(BaseEstimator, TransformerMixin):
    """
    A robust preprocessing pipeline designed for financial time-series data.
    
    This class handles the transformation of raw financial features into a 
    Gaussian-distributed format suitable for linear models (like Ridge Regression).
    
    The pipeline performs three critical steps:
    1. Winsorization: Clips extreme outliers to the 1st and 99th percentiles 
       learned from the training set. This prevents market crashes or data errors 
       from skewing the model.
    2. Imputation: Fills missing values with the median. This is preferred 
       over mean imputation for financial data which often contains outliers.
    3. Rank-Gauss Transformation: Uses `QuantileTransformer` to map the 
       distribution to a Normal (Bell Curve) distribution. This handles the 
       non-normal, fat-tailed nature of financial returns.

    Attributes:
        clip_lower_ (dict): Learned 1st percentile boundaries.
        clip_upper_ (dict): Learned 99th percentile boundaries.
    """
    def __init__(self, continuous_cols, binary_cols):
        self.cont_cols = continuous_cols
        self.bin_cols = binary_cols
        self.clip_lower_ = {}
        self.clip_upper_ = {}
        self.imputer_ = SimpleImputer(strategy='median')
        self.pt_ = QuantileTransformer(output_distribution='normal', random_state=42)

    def fit(self, X, y=None):
        for c in self.cont_cols:
            self.clip_lower_[c] = X[c].quantile(0.01)
            self.clip_upper_[c] = X[c].quantile(0.99)
            
        self.imputer_.fit(X)
        X_imp = self.imputer_.transform(X)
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
    """
    Dimensionality reduction specifically designed to extract "Super-Factors" 
    from groups of correlated financial features.

    Instead of applying PCA to the whole dataset, this class applies PCA 
    to specific semantic groups (e.g. all 'Momentum' columns, all 'Value' columns).
    
    Key Features:
    1. Noise Filtering: Automatically drops features where >90% of values 
       are identical (sparse/dead signals).
    2. Dominant Signal Extraction: Extracts only the first Principal Component (PC1) 
       to capture the underlying trend of the group.
    3. Sign Alignment: Automatically flips the sign of the extracted factor 
       so it correlates positively with the feature having the highest loading. 
       (e.g. ensures the 'Volatility' factor increases when VIX increases).

    Args:
        groups (dict): Dictionary mapping factor names (e.g. 'P', 'V') to lists of column names.
    """
    def __init__(self, groups):
        self.groups = groups
        self.pcas_ = {}
        self.signs_ = {}
        self.valid_cols_ = {}

    def fit(self, X, y=None):
        for name, cols in self.groups.items():
            available = [c for c in cols if c in X.columns]
            if len(available) < 2: continue
                
            clean = [c for c in available if X[c].round(5).value_counts(normalize=True).iloc[0] < 0.90]
            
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

def engineer_factor_formulas_extended(df_factors):
    """
    Generates non-linear interaction features based on academic financial literature.
    
    This function takes the latent factors extracted by `RobustFactorExtractor` 
    (Price, Volatility, Momentum, Sentiment, Interest, Economy) and creates 
    synthetic features representing specific market phenomena.

    Key Interactions include:
    - Fed Model: Valuation * Rates (Discounting mechanism).
    - Liquidity/Risk Parity: Momentum / Volatility (Trend scaled by risk).
    - Behavioral Gap: Sentiment - Momentum (Divergence between price and psychology).
    - Stagflation: Rates - Economy (Tight money in a weak economy).
    
    Args:
        df_factors (pd.DataFrame): DataFrame containing factors 'F_P', 'F_V', etc.

    Returns:
        pd.DataFrame: Original dataframe with added interaction columns.
    """
    df = df_factors.copy()
    risk = np.exp(df.get('F_V', 0))
    
    F_P, F_I, F_M = df.get('F_P', 0), df.get('F_I', 0), df.get('F_M', 0)
    F_S, F_E, F_V = df.get('F_S', 0), df.get('F_E', 0), df.get('F_V', 0)

    df['Int_Fed_Model'] = F_P * F_I
    df['Int_Liquidity'] = (F_M / risk).clip(-5, 5)
    df['Int_Behavioral_Gap'] = F_S - F_M
    df['Int_Val_Mom'] = F_P * F_M
    df['Int_Panic'] = F_S * F_V
    
    df['Int_Stagflation'] = F_I - F_E
    df['Int_Macro_Fair_Val'] = F_P - F_E
    df['Int_Blowoff'] = F_M * F_V
    df['Int_Rate_Stress'] = F_I * F_V
    df['Int_Fake_Rally'] = F_M - F_E
    
    df['Int_Irrational_Exuberance'] = F_P * F_S
    df['Int_Fighting_Fed'] = F_S + F_I
    df['Int_Boom_Cycle'] = F_M + F_E
    df['Int_Hype_Train'] = F_S + F_M
    df['Int_Discount_Factor'] = F_I + F_V
    
    df['Int_Fragile_Valuation'] = F_P - F_V
    df['Int_Confirmed_Fed'] = (F_I - F_P) * F_M
    df['Int_Crash_Eq'] = (F_S - F_M) * F_V
    df['Int_Taylor_Dev'] = F_I - (F_P + F_E)
    
    return df

def get_normalized_weights(n_samples, half_life_years):
    """
    Generates normalized exponential decay sample weights for time-series training.

    Financial markets change over time (regime shifts). This function assigns 
    higher weights to recent data points and lower weights to distant history 
    based on a half-life decay.

    Crucial Detail: The weights are normalized so that `sum(weights) == n_samples`.
    This prevents the regularization strength (Alpha) in models like Ridge/LGBM 
    from being distorted by the magnitude of the weights.

    Args:
        n_samples (int): Total number of rows in the training set.
        half_life_years (float): The time (in years) for a sample's weight to decay by 50%.

    Returns:
        np.array: Array of sample weights.
    """
    if half_life_years is None: return np.ones(n_samples)
        
    hl_days = half_life_years * 252
    t = np.arange(n_samples)
    raw = np.power(2, (t - (n_samples-1)) / hl_days)
    
    return raw * (n_samples / np.sum(raw))

def optimize_scale(y_true, y_pred, risk_free):
    """
    Calculates the optimal global leverage scalar (Alpha) to target a specific volatility.

    This function solves an optimization problem to find a scalar `S` such that:
    `Position = clip(Prediction * S, 0, 2)`
    results in a strategy with an annualized volatility closest to `TARGET_VOL` (17%).

    This is a "Volatility Targeting" approach, ensuring the model maximizes 
    its risk budget without exceeding the Hull metric's penalty thresholds.

    Args:
        y_true (np.array): Actual forward returns.
        y_pred (np.array): Raw model predictions.
        risk_free (np.array): Risk-free rate series.

    Returns:
        float: The optimal scalar (Alpha).
    """
    def obj(scale):
        pos = np.clip(y_pred * scale, 0.0, 2.0)
        strat_ret = risk_free * (1 - pos) + pos * y_true
        return (np.std(strat_ret) * np.sqrt(252) - TARGET_VOL)**2
        
    res = minimize_scalar(obj, bounds=(1, 5000), method='bounded')
    
    return res.x

# ===============================================
#       --- MODEL TRAINING & ENSEMBLING ---
# ===============================================
print("--- STARTING OPTIMIZED ENSEMBLE PIPELINE ---")

TRAIN_PATH = "/kaggle/input/hull-tactical-market-prediction/train.csv"
print("Loading data...")
df = pd.read_csv(TRAIN_PATH)

# OPTIMIZATION: Cast to float32 to save RAM/Compute
for col in df.select_dtypes(include=['float64']).columns:
    df[col] = df[col].astype('float32')

y_full = df['forward_returns']
rf_full = df['risk_free_rate']
y_excess = y_full - rf_full

# Found through orthogonality analysis using heatmaps
surviving_features = [
    'D1', 'D4', 'D5', 'D6', 'D8',
    'E6', 'E8', 'E11', 'E12', 'E13', 'E19', 'E20', 'E15',
    'I2', 'I4', 'I5', 'I8', 'I3',
    'M1', 'M2', 'M4', 'M8', 'M9', 'M10', 'M11', 'M18', 'M6', 'M12', 'M17',
    'P1', 'P4', 'P5', 'P6', 'P7', 'P10', 'P13', 'P8', 'P12',
    'S2', 'S5', 'S6', 'S11', 'S12', 'S8',
    'V2', 'V5', 'V7', 'V10', 'V11', 'V13', 'V3'
]

# Separate binary (d) and categorical (c) columns for granular processing
d_cols = [c for c in surviving_features if c.startswith('D')]
c_cols = [c for c in surviving_features if c not in d_cols]

X_full = df[surviving_features].replace([np.inf, -np.inf], np.nan)

# Preprocessing
print("Fitting Preprocessor & Factor Engine...")
preprocessor = QuantPreProcessor(c_cols, d_cols)
preprocessor.fit(X_full)
X_proc = preprocessor.transform(X_full)

# Factor Extraction
factor_engine = RobustFactorExtractor({
    'P': [c for c in surviving_features if c.startswith('P')],
    'V': [c for c in surviving_features if c.startswith('V')],
    'M': [c for c in surviving_features if c.startswith('M')],
    'S': [c for c in surviving_features if c.startswith('S')],
    'I': [c for c in surviving_features if c.startswith('I')],
    'E': [c for c in surviving_features if c.startswith('E')],
})

factor_engine.fit(X_proc)
X_factors = factor_engine.transform(X_proc)

# Feature Engineering
print("Engineering Features...")
X_eng = engineer_factor_formulas_extended(X_factors)
for d in d_cols: X_eng[d] = X_full[d].values

# --- Datasets ---
# Trees: Full Information
X_joined = X_eng.join(X_proc, rsuffix='_proc').fillna(0)

# Linear: Validated Signal Only
X_ridge = pd.DataFrame(index=X_joined.index)

for col in RIDGE_FEATURES:
    if col in X_joined.columns: X_ridge[col] = X_joined[col]
    elif col in X_proc.columns: X_ridge[col] = X_proc[col]
    else: X_ridge[col] = 0.0
        
X_ridge = X_ridge.fillna(0)

weights = get_normalized_weights(len(X_joined), 10)

del df, X_factors, X_eng
gc.collect()

# --- TRAIN MODELS (STRATEGIC DIVERSITY) ---


print(f"Training Ridge (Weight: {W_RIDGE})...")
model_ridge = Ridge(alpha=10000.0)
model_ridge.fit(X_ridge, y_excess, sample_weight=weights)


print(f"Training LightGBM (Weight: {W_LGBM})...")
# STRATEGY: 'Leaf-wise' growth with L1 Reg (Lasso) to ignore noise
model_lgbm = lgb.LGBMRegressor(
    n_estimators=600, 
    learning_rate=0.01, 
    num_leaves=31,        # Standard LGBM depth
    reg_lambda=10.0,      # L2 Reg
    reg_alpha=1.0,        # L1 Reg (Feature Selection)
    subsample=0.8, 
    colsample_bytree=0.8, 
    random_state=42, verbose=-1, n_jobs=-1
)
model_lgbm.fit(X_joined, y_excess, sample_weight=weights)


print(f"Training XGBoost (Weight: {W_XGB})...")
# STRATEGY: Deeper trees (Depth 5) to find interactions + L1 Reg
model_xgb = xgb.XGBRegressor(
    n_estimators=600, 
    learning_rate=0.01, 
    max_depth=5,          # Deeper than others
    reg_lambda=10.0, 
    reg_alpha=1.0,        # L1 Reg
    subsample=0.8, 
    colsample_bytree=0.8, 
    random_state=42, n_jobs=-1, tree_method='hist'
)
model_xgb.fit(X_joined, y_excess, sample_weight=weights)


print(f"Training CatBoost (Weight: {W_CBT})...")
# STRATEGY: Shallow Symmetric Trees (Depth 4) for stability
model_cbt = cbt.CatBoostRegressor(
    iterations=600, 
    learning_rate=0.01, 
    depth=4,              # Shallow/Stable
    l2_leaf_reg=5, 
    random_state=42, verbose=0, allow_writing_files=False, thread_count=-1
)
model_cbt.fit(X_joined, y_excess, sample_weight=weights)


# --- OPTIMIZATION ---
print("Optimizing Global Ensemble Alpha...")

# Generate Predictions
p_r = model_ridge.predict(X_ridge)

# Clip Trees to prevent Black Swan overfitting
p_l = np.clip(model_lgbm.predict(X_joined), -TREE_CLIP, TREE_CLIP)
p_x = np.clip(model_xgb.predict(X_joined), -TREE_CLIP, TREE_CLIP)
p_c = np.clip(model_cbt.predict(X_joined), -TREE_CLIP, TREE_CLIP)

raw_ensemble = (p_r * W_RIDGE) + (p_l * W_LGBM) + (p_x * W_XGB) + (p_c * W_CBT)

# Volatility Scalar
vol_slow = y_full.ewm(span=SLOW_SPAN, adjust=False).std()
vol_fast = y_full.ewm(span=FAST_SPAN, adjust=False).std()
eff_vol = np.maximum(vol_slow, vol_fast).shift(1).bfill()
train_vol_scalar = (0.17 / eff_vol).fillna(1.0).clip(0, MAX_LEVERAGE)

scaled_train_signal = raw_ensemble * train_vol_scalar.values

# Hurdle to only take higher confidence bets
abs_sig = np.abs(scaled_train_signal)
thresh = pd.Series(abs_sig).rolling(HURDLE_WINDOW).quantile(HURDLE_PCT).shift(1).fillna(0)
mask = np.where(abs_sig >= thresh, 1.0, 0.0)

final_train_signal = scaled_train_signal * mask

# Optimize (alpha)
ALPHA = optimize_scale(y_full.values, final_train_signal, rf_full.values)
print(f"   >>> Optimized Alpha: {ALPHA:.4f}")

# Inference Preparation
history_returns = y_full.tail(200).tolist()
history_shadow_preds = np.abs(final_train_signal[-200:]).tolist()
history_df = X_full.tail(10)

del X_joined, X_ridge, raw_ensemble, scaled_train_signal
gc.collect()

print("READY FOR INFERENCE.")

# ===============================================
#       --- INFERENCE SERVER (CORRECTED) ---
# ===============================================
def predict(test_batch: pd.DataFrame) -> pd.DataFrame:
    global history_df, history_returns, history_shadow_preds
    
    if not isinstance(test_batch, pd.DataFrame): 
        test_batch = test_batch.to_pandas()
    if 'date_id' in test_batch.columns: 
        test_batch = test_batch.set_index('date_id')

    # 1. Update Histories (Float32)
    curr_feats = test_batch[surviving_features].replace([np.inf, -np.inf], np.nan).astype('float32')
    history_df = pd.concat([history_df, curr_feats], axis=0)
    
    if 'lagged_forward_returns' in test_batch.columns:
        new_rets = test_batch['lagged_forward_returns'].dropna().tolist()
        history_returns.extend(new_rets)

    # Optimization: Keep buffers tight
    if len(history_df) > 20: history_df = history_df.iloc[-20:] 
    if len(history_returns) > 200: history_returns = history_returns[-200:]
    if len(history_shadow_preds) > 200: history_shadow_preds = history_shadow_preds[-200:]
    
    if len(history_df) < 1: 
        return pd.DataFrame({'prediction': [0.0]*len(test_batch)}, index=test_batch.index)

    # 2. Pipeline
    X_raw = history_df
    X_proc = preprocessor.transform(X_raw)
    X_fact = factor_engine.transform(X_proc)
    X_eng = engineer_factor_formulas_extended(X_fact)
            
    for d in d_cols: 
        if d in X_raw.columns: X_eng[d] = X_raw[d].values
    
    # 3. Features
    X_curr_all = X_eng.join(X_proc, rsuffix='_proc')
    X_curr_ridge = pd.DataFrame(index=X_curr_all.index)
    
    for col in RIDGE_FEATURES:
        if col in X_curr_all.columns: X_curr_ridge[col] = X_curr_all[col]
        elif col in X_proc.columns: X_curr_ridge[col] = X_proc[col]
        else: X_curr_ridge[col] = 0.0
    
    indices = test_batch.index
    
    # Fillna(0) to handle any edge case missing values
    X_target_all = X_curr_all.reindex(indices).fillna(0)
    X_target_ridge = X_curr_ridge.reindex(indices).fillna(0)

    # 4. Predict
    p_r = model_ridge.predict(X_target_ridge)
    
    # Clip Trees
    p_l = np.clip(model_lgbm.predict(X_target_all), -TREE_CLIP, TREE_CLIP)
    p_x = np.clip(model_xgb.predict(X_target_all), -TREE_CLIP, TREE_CLIP)
    p_c = np.clip(model_cbt.predict(X_target_all), -TREE_CLIP, TREE_CLIP)

    # 5. Model Blending
    raw_pred = (p_r * W_RIDGE) + (p_l * W_LGBM) + (p_x * W_XGB) + (p_c * W_CBT)

    # 6. Volatility Scaling
    vol_scalar = 1.0
    
    if len(history_returns) >= 5:
        ret_s = pd.Series(history_returns)
        v_slow = ret_s.ewm(span=SLOW_SPAN, adjust=False).std().iloc[-1]
        v_fast = ret_s.ewm(span=FAST_SPAN, adjust=False).std().iloc[-1]
        
        eff_vol = max(v_slow, v_fast)
        if eff_vol > 0:
            vol_scalar = min(0.17 / eff_vol, MAX_LEVERAGE)

    scaled_pred = raw_pred * vol_scalar

    # 7. Hurdle threshold (only take trades w/ over 20% confidence)
    trade_mask = 1.0
    
    if len(history_shadow_preds) >= 20:
        thresh = np.percentile(history_shadow_preds[-HURDLE_WINDOW:], HURDLE_PCT * 100)
        if np.abs(scaled_pred[0]) < thresh: trade_mask = 0.0
    
    history_shadow_preds.append(np.abs(scaled_pred[0]))

    # 8. Final
    final_pos = np.clip(scaled_pred * ALPHA * trade_mask, 0.0, 2.0)
    
    return pd.DataFrame({'prediction': final_pos}, index=test_batch.index)

inference_server = kaggle_evaluation.default_inference_server.DefaultInferenceServer(predict)

if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    inference_server.serve()
else:
    inference_server.run_local_gateway(('/kaggle/input/hull-tactical-market-prediction/',))