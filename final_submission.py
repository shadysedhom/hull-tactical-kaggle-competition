import os
import numpy as np
import pandas as pd
import kaggle_evaluation.default_inference_server
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import QuantileTransformer
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from scipy.optimize import minimize_scalar

# ===============================================
# --- CLASS DEFINITIONS (PIPELINE COMPONENTS) ---
# ===============================================
class QuantPreProcessor(BaseEstimator, TransformerMixin):
    """
    Handles missing values and non-normal distributions.
    
    Logic:
    1. Winsorization: Clips outliers to 1st/99th percentiles to prevent extreme moves.
    2. Imputation: Fills NaNs with Median (robust to outliers).
    3. Transformation: QuantileTransformer forces data into a Gaussian Bell Curve,
       which is optimal for Linear Models (Ridge).
    """
    def __init__(self, continuous_cols, binary_cols):
        self.cont_cols = continuous_cols
        self.bin_cols = binary_cols
        self.clip_lower_ = {}
        self.clip_upper_ = {}
        self.imputer_ = None
        self.pt_ = None

    def fit(self, X, y=None):
        # Calculate Winsorization Bounds (1st/99th percentile)
        for c in self.cont_cols:
            self.clip_lower_[c] = X[c].quantile(0.01)
            self.clip_upper_[c] = X[c].quantile(0.99)

        # Fit Imputer (Median) for Linear model as we have lots of missing values.
        # This method safely "turns off" the missing features without introducing false signals. 
        self.imputer_ = SimpleImputer(strategy='median')
        self.imputer_.fit(X)

        # Use QuantileTransformer
        # Output = Normal/Gaussian, which forces the data into a Bell Curve   
        X_imp = self.imputer_.transform(X)
        self.pt_ = QuantileTransformer(output_distribution='normal', random_state=42)
        self.pt_.fit(X_imp)

        return self

    def transform(self, X):
        X_out = X.copy()

        # Apply Safe clipping with pre-calculated bounds
        for c in self.cont_cols:
            if c in self.clip_lower_:
                X_out[c] = X_out[c].clip(lower=self.clip_lower_[c], upper=self.clip_upper_[c])

        # Apply Imputation & Transformation
        X_np = self.imputer_.transform(X_out)
        X_np = self.pt_.transform(X_np)
        return pd.DataFrame(X_np, columns=X.columns, index=X.index)

class RobustFactorExtractor(BaseEstimator, TransformerMixin):
    """
    Dimensionality Reduction via PCA on feature groups.
    
    Logic:
    Reduces noise by extracting the dominant signal (PC1) from correlated groups
    (e.g. Price, Volatility, Momentum). Filters out static features first.
    """
    def __init__(self, groups):
        self.groups = groups
        self.pcas_ = {}
        self.signs_ = {}
        self.valid_cols_ = {}

    def fit(self, X, y=None):
        for name, cols in self.groups.items():
            # Robust Check: ensure cols exist in X
            available_cols = [c for c in cols if c in X.columns]
            if len(available_cols) < 2: continue

            # --- OPTIMIZATION 1: NOISE FILTERING ---
            # Filter out columns where >90% of the data is identical (spikes/low info).
            # This prevents sparse features from hijacking the PCA.
            clean = [c for c in available_cols if X[c].round(5).value_counts(normalize=True).iloc[0] < 0.90]
            if len(clean) < 2: continue
            self.valid_cols_[name] = clean

            # --- FIT PCA ---
            # We only want the dominant signal (PC1)
            pca = PCA(n_components=1, random_state=42)
            pca.fit(X[clean])
            self.pcas_[name] = pca

            # --- OPTIMIZATION 2: LEADER ALIGNMENT ---
            # Align the factor sign to the feature with the highest loading (weight).
            # This aids interpretability (e.g. F_V goes up when V1 goes up).    
            loadings = pca.components_[0]
            leader_idx = np.argmax(np.abs(loadings))
            self.signs_[name] = np.sign(loadings[leader_idx])
        return self

    def transform(self, X):
        X_out = pd.DataFrame(index=X.index)
        for name, _ in self.groups.items():
            if name in self.pcas_:
                cols = self.valid_cols_[name]
                # Ensure columns align
                if all(c in X.columns for c in cols):
                    pc1 = self.pcas_[name].transform(X[cols]).flatten()
                    X_out[f'F_{name}'] = pc1 * self.signs_[name]
        return X_out

# --- Feature Engineering ---
def engineer_factor_formulas_extended(df_factors):
    df = df_factors.copy()
    risk = np.exp(df['F_V'])

    df['Int_Fed_Model'] = df['F_P'] * df['F_I']
    df['Int_Liquidity'] = (df['F_M'] / risk).clip(-5, 5)
    df['Int_Behavioral_Gap'] = df['F_S'] - df['F_M']
    df['Int_Val_Mom'] = df['F_P'] * df['F_M']
    df['Int_Panic'] = df['F_S'] * df['F_V']

    df['Int_Stagflation'] = df['F_I'] - df['F_E']
    df['Int_Macro_Fair_Val'] = df['F_P'] - df['F_E']
    df['Int_Blowoff'] = df['F_M'] * df['F_V']
    df['Int_Rate_Stress'] = df['F_I'] * df['F_V']
    df['Int_Fake_Rally'] = df['F_M'] - df['F_E']

    df['Int_Irrational_Exuberance'] = df['F_P'] * df['F_S']
    df['Int_Fighting_Fed'] = df['F_S'] + df['F_I']
    df['Int_Boom_Cycle'] = df['F_M'] + df['F_E']
    df['Int_Hype_Train'] = df['F_S'] + df['F_M']
    df['Int_Discount_Factor'] = df['F_I'] + df['F_V']

    df['Int_Fragile_Valuation'] = df['F_P'] - df['F_V']
    df['Int_Confirmed_Fed'] = (df['F_I'] - df['F_P']) * df['F_M']
    df['Int_Crash_Eq'] = (df['F_S'] - df['F_M']) * df['F_V']
    df['Int_Taylor_Dev'] = df['F_I'] - (df['F_P'] + df['F_E'])

    return df

def get_normalized_weights(n_samples, half_life_years):
    """
    Generates Exponential Decay Sample Weights.

    Logic:
    Recent data is more predictive than ancient data. We weight samples
    based on a 'Half-Life'. Weights are normalized so sum(W) = N_samples
    to prevent Ridge regularization distortion.
    """
    if half_life_years is None: return np.ones(n_samples)
    hl_days = half_life_years * 252
    t = np.arange(n_samples)

    # t - (N-1) ensures the last day has weight 1.0 (2^0)
    raw = np.power(2, (t - (n_samples-1)) / hl_days)
    return raw * (n_samples / np.sum(raw))

def optimize_scale(y_true, y_pred, risk_free):
    """
    Finds the optimal scalar to map raw predictions to position size [0, 2].

    Objective:
    Target exactly 17% Strategy Volatility (0.17) on the historical dataset.
    This maximizes the Hull Score by utilizing the allowed risk budget safe-zone.
    """
    def obj(scale):
        pos = np.clip(y_pred * scale, 0.0, 2.0)
        strat_ret = risk_free * (1 - pos) + pos * y_true
        return (np.std(strat_ret) * np.sqrt(252) - 0.17)**2 # Target 17% specifically

    res = minimize_scalar(obj, bounds=(1, 5000), method='bounded')
    return res.x

# ======================================
# ----------- TRAINING LOGIC -----------
# ======================================
print("TRAINING MODEL ON THE FLY...")

# Find Data Path (Robust)
TRAIN_PATH = "/kaggle/input/hull-tactical-market-prediction/train.csv"

# Strategy Note: We train on 100% of available data (Train + Validation combined)
# to ensure the model captures the most recent market regimes.
df = pd.read_csv(TRAIN_PATH)
y_full = df['forward_returns']
rf_full = df['risk_free_rate']

# Feature Selection: Based on rigorous correlation and orthogonality analysis
surviving_features = [
    'D1', 'D4', 'D5', 'D6', 'D8',
    'E6', 'E8', 'E11', 'E12', 'E13', 'E19', 'E20', 'E15',
    'I2', 'I4', 'I5', 'I8', 'I3',
    'M1', 'M2', 'M4', 'M8', 'M9', 'M10', 'M11', 'M18', 'M6', 'M12', 'M17',
    'P1', 'P4', 'P5', 'P6', 'P7', 'P10', 'P13', 'P8', 'P12',
    'S2', 'S5', 'S6', 'S11', 'S12', 'S8',
    'V2', 'V5', 'V7', 'V10', 'V11', 'V13', 'V3'
]

# Separate features by type for specific processing
d_cols = [c for c in surviving_features if c.startswith('D')]
c_cols = [c for c in surviving_features if c not in d_cols]

# Clean infinities to prevent solver crashes
X_full = df[surviving_features].replace([np.inf, -np.inf], np.nan)

# Train Preprocessing
preprocessor = QuantPreProcessor(c_cols, d_cols)
preprocessor.fit(X_full)
X_proc = preprocessor.transform(X_full)

# Factor Extraction
cols_surv_all = X_full.columns

groups = {
    'P': [c for c in cols_surv_all if c.startswith('P')],
    'V': [c for c in cols_surv_all if c.startswith('V')],
    'M': [c for c in cols_surv_all if c.startswith('M')],
    'S': [c for c in cols_surv_all if c.startswith('S')],
    'I': [c for c in cols_surv_all if c.startswith('I')],
    'E': [c for c in cols_surv_all if c.startswith('E')],
}

factor_engine = RobustFactorExtractor(groups)
factor_engine.fit(X_proc)
X_factors = factor_engine.transform(X_proc)

# Feature Engineering
X_eng = engineer_factor_formulas_extended(X_factors)
cols_trend = X_eng.columns.tolist()

# Generate 5-day trends (deltas)
for c in cols_trend:
    X_eng[f'TREND_{c}'] = X_eng[c] - X_eng[c].shift(5)

# Add Dummies back (unprocessed)
for d in d_cols:
    X_eng[d] = X_full[d].values

# EXACT "Winning" Feature List from Google Colab Time Series Cross Validation Testing
FINAL_INTERACTIONS_LIST = [
    'Int_Fed_Model', 'Int_Behavioral_Gap', 'Int_Val_Mom', 'Int_Macro_Fair_Val',
    'D8', 'D1', 'D4', 'E6', 'I5', 'M2', 'M8', 'M10', 'M17', 'I8',
    'Int_Irrational_Exuberance', 'Int_Confirmed_Fed', 'Int_Liquidity'
]

# I use a mix of Engineered Interactions (from X_eng) and 
# Raw Processed Features (from X_proc, like E6, I5).
# We join them to make all features available.
X_joined = X_eng.join(X_proc, rsuffix='_proc')

# Select ONLY the 17 features from the winning list
X_train_final = pd.DataFrame(index=X_joined.index)

for col in FINAL_INTERACTIONS_LIST:
    if col in X_joined.columns:
        X_train_final[col] = X_joined[col]
    elif col in X_proc.columns:
        # Fallback if it wasn't in X_eng (e.g. E6, I5)
        X_train_final[col] = X_proc[col]

# Handle NaNs from shifting
X_final = X_train_final.fillna(0)

# ==========================================
#  ---- MODEL TRAINING (EXCESS RETURN) ----
# ==========================================
print("Training Weighted Ridge (Excess Returns)...")

# Target: Excess Returns (Total - RiskFree)
# Motivation: Isolate pure Alpha, independent of the Interest Rate cycle.
y_excess = y_full - rf_full

# Weights: Half-Life 10 Years (Regime Adaptation)
weights = get_normalized_weights(len(X_final), 10)

# Use fixed alpha from backtest to speed up training
model = Ridge(alpha=10000.0) # Using best found alpha
model.fit(X_final, y_excess, sample_weight=weights)


# ==========================================
# ---- PARAMETER OPTIMIZATION & SEEDING ----
# ==========================================

# --- Configuration ---
SLOW_SPAN = 30
FAST_SPAN = 3
TARGET_VOL = 0.17
MAX_LEVERAGE = 10.0
HURDLE_WINDOW = 60
HURDLE_PCT = 0.20
ALPHA = 158.0 # <--- Using a safe Alpha value obtained from testing.

# --- Generate Seeds ---

# Calculate Volatility Scalar (Asymmetric 30/3)
# Logic: Use the Max of Slow (30d) and Fast (3d) volatility estimates.
# This creates a "Panic Button" that cuts leverage instantly during crashes.
vol_slow = y_full.ewm(span=SLOW_SPAN, adjust=False).std()
vol_fast = y_full.ewm(span=FAST_SPAN, adjust=False).std()
eff_vol = np.maximum(vol_slow, vol_fast).shift(1).bfill()

# Target 17% Volatility. Cap at 10x leverage
vol_scalar_series = (TARGET_VOL / eff_vol).fillna(1.0).clip(0, MAX_LEVERAGE)

# Shadow Seed Buffers
X_seed = X_final.tail(200)
vol_seed = vol_scalar_series.tail(200).values
raw_seed = model.predict(X_seed) # Optimize Global Scale (Alpha)
scaled_seed = raw_seed * vol_seed

# EXTRACT BUFFERS
history_returns = y_full.tail(200).tolist()
history_shadow_preds = np.abs(scaled_seed).tolist()[-60:]
history_df = X_full.tail(10)

COLS_SURV = surviving_features
COLS_MODEL = X_final.columns.tolist()

print("TRAINING COMPLETE. READY FOR INFERENCE.")

# ==========================================
# ------------ PREDICT FUNCTION ------------
# ==========================================
def predict(test_batch: pd.DataFrame) -> pd.DataFrame:
    # Use globals to maintain state across API calls
    global history_df, history_returns, history_shadow_preds

    # 1. Update Data
    if not isinstance(test_batch, pd.DataFrame):
        test_batch = test_batch.to_pandas()

    # Set index to date_id to prevent duplicates and ensure alignment
    if 'date_id' in test_batch.columns:
        test_batch = test_batch.set_index('date_id')

    # Update Feature History (For Trends)
    # We only need the surviving features columns
    current_features = test_batch[COLS_SURV].replace([np.inf, -np.inf], np.nan)
    history_df = pd.concat([history_df, current_features], axis=0)
    
    # Update Return History (For Volatility)
    if 'lagged_forward_returns' in test_batch.columns:
        new_rets = test_batch['lagged_forward_returns'].dropna().tolist()
        history_returns.extend(new_rets)

    # Trim buffers
    if len(history_df) > 200: history_df = history_df.iloc[-200:]
    if len(history_returns) > 200: history_returns = history_returns[-200:]
    if len(history_shadow_preds) > 200: history_shadow_preds = history_shadow_preds[-200:]

    # Cold Start Safety
    # We need at least 6 rows to calculate a 5-day shift trend
    if len(history_df) < 6:
        return pd.DataFrame({'prediction': [0.0] * len(test_batch)}, index=test_batch.index)

    # 2. Pipeline
    X_raw = history_df
    X_processed = preprocessor.transform(X_raw)
    
    # Handle preprocessor output type (preserve index)
    if isinstance(X_processed, np.ndarray):
        X_processed = pd.DataFrame(X_processed, index=X_raw.index, columns=preprocessor.get_feature_names_out())
    else:
        X_processed.index = X_raw.index

    X_factors = factor_engine.transform(X_processed)
    X_eng = engineer_factor_formulas_extended(X_factors)

    cols_trend_rt = X_eng.columns.tolist()

    for c in X_eng.columns.tolist():
        X_eng[f'TREND_{c}'] = X_eng[c] - X_eng[c].shift(5)

    for d in d_cols:
        if d in X_raw.columns:
            X_eng[d] = X_raw[d].values

    # 3. Predict
    # We only want to predict for the current batch indices
    current_indices = test_batch.index

    # --- Join Engineered and Processed features ---
    # We must make E6, I5, M2, etc. available for selection, just like in training.
    X_joined_rt = X_eng.join(X_processed, rsuffix='_proc')
    
    # Reindex aligns the features with the model columns (the 17 features)
    X_final_rt = X_joined_rt.reindex(current_indices, columns=COLS_MODEL).fillna(0)
    
    raw_pred = model.predict(X_final_rt)

    # 4. Volatility Targeting (Asym 30/3)
    vol_scalar = 1.0
    if len(history_returns) >= 5:
        ret_series = pd.Series(history_returns)
        # Calculate daily volatility
        vol_slow = ret_series.ewm(span=SLOW_SPAN, adjust=False).std().iloc[-1]
        vol_fast = ret_series.ewm(span=FAST_SPAN, adjust=False).std().iloc[-1]
        eff_vol = max(vol_slow, vol_fast)
        eff_vol = max(eff_vol, 0.0001)

        # Match Colab: Annual Target / Daily Volatility
        vol_scalar = min(TARGET_VOL / eff_vol, MAX_LEVERAGE)

    scaled_pred = raw_pred * vol_scalar

    # 5. Dynamic Hurdle (20%)
    trade_mask = 1.0
    if len(history_shadow_preds) >= 20:
        thresh = np.percentile(history_shadow_preds[-HURDLE_WINDOW:], HURDLE_PCT * 100)
        current_abs = np.abs(scaled_pred)
        trade_mask = np.where(current_abs < thresh, 0.0, 1.0)

    # Update Shadow Buffer
    history_shadow_preds.extend(np.abs(scaled_pred).tolist())
    if len(history_shadow_preds) > 200: history_shadow_preds = history_shadow_preds[-200:]

    # 6. Sizing
    final_signal = scaled_pred * ALPHA * trade_mask
    final_pos = np.clip(final_signal, 0.0, 2.0)
    final_pos = np.maximum(final_pos, 0.0) # Ensures no negative zero output (-0.0)

    return pd.DataFrame({'prediction': final_pos}, index=test_batch.index)

# SERVER
inference_server = kaggle_evaluation.default_inference_server.DefaultInferenceServer(predict)

if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    inference_server.serve()
else:
    inference_server.run_local_gateway(('/kaggle/input/hull-tactical-market-prediction/',))
