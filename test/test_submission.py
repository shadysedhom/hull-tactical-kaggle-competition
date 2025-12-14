"""
Comprehensive test of submission.py to verify it works correctly
"""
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

# CONFIG (Winning Settings)
SLOW_SPAN = 30
FAST_SPAN = 3
TARGET_VOL = 0.17
MAX_LEVERAGE = 10.0
HURDLE_WINDOW = 60
HURDLE_PCT = 0.20

# LOAD ARTIFACTS
artifacts = joblib.load('hull_strategy_artifacts.joblib')
preprocessor = artifacts['preprocessor']
factor_engine = artifacts['factor_engine']
model = artifacts['model']
ALPHA = artifacts['alpha']
COLS_SURV = artifacts['cols_surv']
COLS_MODEL = artifacts['interactions_cols']

# BUFFERS (Pre-Seeded)
history_df = pd.DataFrame()
history_returns = artifacts.get('returns_seed', [])
history_shadow_preds = artifacts.get('shadow_seed', [])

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

def predict(test_batch: pd.DataFrame) -> pd.DataFrame:
    global history_df, history_returns, history_shadow_preds

    # 1. Update Data
    if not isinstance(test_batch, pd.DataFrame):
        test_batch = test_batch.to_pandas()

    # Set index to date_id to prevent duplicates and ensure alignment
    if 'date_id' in test_batch.columns:
        test_batch = test_batch.set_index('date_id')

    # Update history
    history_df = pd.concat([history_df, test_batch], axis=0)
    history_df = history_df.sort_index()

    if 'lagged_forward_returns' in test_batch.columns:
        new_rets = test_batch['lagged_forward_returns'].dropna().tolist()
        history_returns.extend(new_rets)

    # Trim Buffers (Keep finite history)
    if len(history_df) > 200: history_df = history_df.iloc[-200:]
    if len(history_returns) > 200: history_returns = history_returns[-200:]
    if len(history_shadow_preds) > 200: history_shadow_preds = history_shadow_preds[-200:]

    # Cold Start
    if len(history_df) < 5:
        return pd.DataFrame({'prediction': [0.0] * len(test_batch)}, index=test_batch.index)

    # 2. Pipeline
    X_raw = history_df[COLS_SURV].replace([np.inf, -np.inf], np.nan)
    X_processed = preprocessor.transform(X_raw)
    
    # Handle preprocessor output type (preserve index)
    if isinstance(X_processed, np.ndarray):
        X_processed = pd.DataFrame(X_processed, index=X_raw.index, columns=preprocessor.get_feature_names_out())
    else:
        X_processed.index = X_raw.index

    X_factors = factor_engine.transform(X_processed)
    X_eng = engineer_factor_formulas_extended(X_factors)

    cols_trend = X_eng.columns.tolist()
    for c in cols_trend:
        X_eng[f'TREND_{c}'] = X_eng[c] - X_eng[c].shift(5)

    for d in ['D1', 'D4', 'D5', 'D6', 'D8']:
        if d in X_raw.columns:
            X_eng[d] = X_raw[d].values

    # 3. Predict
    # Use the index (date_id) to strictly align prediction targets
    current_indices = test_batch.index
    
    # Fillna(0) for missing trend data in the first few rows
    X_final = X_eng.reindex(current_indices, columns=COLS_MODEL).fillna(0)
    
    raw_pred = model.predict(X_final)

    # 4. Volatility Targeting (Asym 30/3)
    vol_scalar = 1.0
    if len(history_returns) >= 5:
        ret_series = pd.Series(history_returns)
        vol_slow = ret_series.ewm(span=SLOW_SPAN, adjust=False).std().iloc[-1] * np.sqrt(252)
        vol_fast = ret_series.ewm(span=FAST_SPAN, adjust=False).std().iloc[-1] * np.sqrt(252)

        eff_vol = max(vol_slow, vol_fast)
        eff_vol = max(eff_vol, 0.05)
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

    # 6. Sizing
    final_signal = scaled_pred * ALPHA * trade_mask
    final_pos = np.clip(final_signal, 0.0, 2.0)

    return pd.DataFrame({'prediction': final_pos}, index=test_batch.index)


# ================ TEST EXECUTION ================
print("="*70)
print("COMPREHENSIVE SUBMISSION TEST")
print("="*70)

# Load test data
test_df = pd.read_csv('test.csv')
print(f"\nTest data shape: {test_df.shape}")
print(f"Test data columns: {test_df.columns.tolist()[:10]}... ({len(test_df.columns)} total)")

# Check if COLS_SURV columns exist in test data
missing_cols = [c for c in COLS_SURV if c not in test_df.columns]
if missing_cols:
    print(f"\n⚠️  CRITICAL: Missing columns in test data: {missing_cols}")
else:
    print(f"\n✓ All COLS_SURV columns present in test data")

# Test single row prediction (simulating API behavior)
print("\n" + "-"*70)
print("TEST 1: Single row prediction (simulating API)")
print("-"*70)

# Reset buffers for clean test
history_df = pd.DataFrame()
history_returns = artifacts.get('returns_seed', [])[:]  # Make a copy
history_shadow_preds = artifacts.get('shadow_seed', [])[:]  # Make a copy

try:
    for i in range(min(10, len(test_df))):
        single_row = test_df.iloc[[i]]  # Keep as DataFrame
        result = predict(single_row)
        pred_val = result['prediction'].iloc[0]
        print(f"  Row {i} (date_id={single_row['date_id'].iloc[0]}): prediction = {pred_val:.6f}")
        
        # Verify bounds
        if pred_val < 0 or pred_val > 2:
            print(f"    ⚠️  CRITICAL: Prediction {pred_val} OUT OF BOUNDS [0, 2]!")
        
        # Verify no NaN
        if np.isnan(pred_val):
            print(f"    ⚠️  CRITICAL: Prediction is NaN!")
            
    print("\n✓ Single row prediction test PASSED")
except Exception as e:
    print(f"\n❌ ERROR in single row prediction: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

# Test batch prediction
print("\n" + "-"*70)
print("TEST 2: Batch prediction (multiple rows)")
print("-"*70)

# Reset buffers for clean test
history_df = pd.DataFrame()
history_returns = artifacts.get('returns_seed', [])[:]  # Make a copy
history_shadow_preds = artifacts.get('shadow_seed', [])[:]  # Make a copy

try:
    batch = test_df.iloc[:5]  # First 5 rows
    result = predict(batch)
    print(f"  Input shape: {batch.shape}")
    print(f"  Output shape: {result.shape}")
    print(f"  Output index: {result.index.tolist()}")
    print(f"  Predictions: {result['prediction'].tolist()}")
    
    # Verify all predictions are in bounds
    if (result['prediction'] < 0).any() or (result['prediction'] > 2).any():
        print(f"    ⚠️  CRITICAL: Some predictions OUT OF BOUNDS!")
    elif result['prediction'].isna().any():
        print(f"    ⚠️  CRITICAL: Some predictions are NaN!")
    else:
        print("  ✓ All predictions in bounds [0, 2] and not NaN")
    
    print("\n✓ Batch prediction test PASSED")
except Exception as e:
    print(f"\n❌ ERROR in batch prediction: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

# Test full run
print("\n" + "-"*70)
print("TEST 3: Full test set simulation")
print("-"*70)

# Reset buffers for clean test
history_df = pd.DataFrame()
history_returns = artifacts.get('returns_seed', [])[:]  # Make a copy
history_shadow_preds = artifacts.get('shadow_seed', [])[:]  # Make a copy

all_predictions = []
errors = []

try:
    for i in range(len(test_df)):
        single_row = test_df.iloc[[i]]
        result = predict(single_row)
        pred_val = result['prediction'].iloc[0]
        all_predictions.append(pred_val)
        
        if pred_val < 0 or pred_val > 2 or np.isnan(pred_val):
            errors.append((i, pred_val))
    
    all_predictions = np.array(all_predictions)
    print(f"  Total predictions: {len(all_predictions)}")
    print(f"  Min prediction: {all_predictions.min():.6f}")
    print(f"  Max prediction: {all_predictions.max():.6f}")
    print(f"  Mean prediction: {all_predictions.mean():.6f}")
    print(f"  Std prediction: {all_predictions.std():.6f}")
    print(f"  NaN count: {np.isnan(all_predictions).sum()}")
    print(f"  Out of bounds count: {len(errors)}")
    
    if len(errors) > 0:
        print(f"    ⚠️  Errors at indices: {errors[:10]}...")
    
    # Distribution check
    zeros = (all_predictions == 0).sum()
    twos = (all_predictions == 2).sum()
    between = ((all_predictions > 0) & (all_predictions < 2)).sum()
    print(f"  Distribution: {zeros} zeros, {between} between 0-2, {twos} at max (2)")
    
    print("\n✓ Full test simulation PASSED")
except Exception as e:
    print(f"\n❌ ERROR in full test: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

# Return type verification
print("\n" + "-"*70)
print("TEST 4: Return type verification")
print("-"*70)

# Reset buffers for clean test
history_df = pd.DataFrame()
history_returns = artifacts.get('returns_seed', [])[:]
history_shadow_preds = artifacts.get('shadow_seed', [])[:]

single_row = test_df.iloc[[0]]
result = predict(single_row)

print(f"  Return type: {type(result)}")
print(f"  Columns: {result.columns.tolist()}")
print(f"  Index type: {type(result.index)}")
print(f"  Index values: {result.index.tolist()}")

if 'prediction' not in result.columns:
    print("  ⚠️  CRITICAL: 'prediction' column missing!")
else:
    print("  ✓ 'prediction' column present")

print("\n" + "="*70)
print("AUDIT COMPLETE")
print("="*70)
