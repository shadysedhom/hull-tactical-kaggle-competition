# ===============================================
# --- VALIDATION BLOCK: ENSEMBLE SANITY CHECK ---
# ===============================================
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def hull_sharpe_score_debug(df_solution, df_submission):
    temp = df_solution.copy()
    temp['position'] = df_submission['prediction'].values
    temp['strategy_returns'] = temp['risk_free_rate'] * (1 - temp['position']) + \
                               temp['position'] * temp['forward_returns']
    
    strategy_excess_returns = temp['strategy_returns'] - temp['risk_free_rate']
    strat_mean_excess = ((1 + strategy_excess_returns).prod()) ** (1 / len(temp)) - 1
    strat_std = temp['strategy_returns'].std()
    
    if strat_std == 0: return {'score': 0}

    trading_days = 252
    ann_sharpe = (strat_mean_excess / strat_std) * np.sqrt(trading_days)
    strat_vol_pct = strat_std * np.sqrt(trading_days) * 100

    market_excess = temp['forward_returns'] - temp['risk_free_rate']
    market_mean_excess = ((1 + market_excess).prod()) ** (1 / len(temp)) - 1
    market_vol_pct = temp['forward_returns'].std() * np.sqrt(trading_days) * 100

    excess_vol = max(0, (strat_vol_pct / market_vol_pct) - 1.2) if market_vol_pct > 0 else 0
    vol_penalty = 1 + excess_vol
    return_gap = max(0, (market_mean_excess - strat_mean_excess) * 100 * trading_days)
    return_penalty = 1 + (return_gap**2) / 100

    score = ann_sharpe / (vol_penalty * return_penalty)

    return {
        'score': score, 'sharpe': ann_sharpe, 'strat_vol': strat_vol_pct,
        'market_vol': market_vol_pct, 'avg_position': temp['position'].mean(),
        'vol_penalty': vol_penalty, 'return_penalty': return_penalty
    }

print("\n--- RECONSTRUCTING DATA FOR VERIFICATION ---")

# 1. Reload Data (Since it was deleted to save RAM)
df_val = pd.read_csv("/kaggle/input/hull-tactical-market-prediction/train.csv")
y_val_full = df_val['forward_returns']
rf_val_full = df_val['risk_free_rate']

# Cast to float32
for col in df_val.select_dtypes(include=['float64']).columns:
    df_val[col] = df_val[col].astype('float32')

# 2. Re-Run Pipeline (Using FITTED objects)
X_val_full = df_val[surviving_features].replace([np.inf, -np.inf], np.nan)
X_proc_val = preprocessor.transform(X_val_full)
X_fact_val = factor_engine.transform(X_proc_val)
X_eng_val = engineer_factor_formulas_extended(X_fact_val)

for d in d_cols: 
    if d in X_val_full.columns: X_eng_val[d] = X_val_full[d].values

# 3. Re-Assemble Datasets
X_joined_val = X_eng_val.join(X_proc_val, rsuffix='_proc').fillna(0)

X_ridge_val = pd.DataFrame(index=X_joined_val.index)
for col in RIDGE_FEATURES:
    if col in X_joined_val.columns: X_ridge_val[col] = X_joined_val[col]
    elif col in X_proc_val.columns: X_ridge_val[col] = X_proc_val[col]
    else: X_ridge_val[col] = 0.0
X_ridge_val = X_ridge_val.fillna(0)

print("--- GENERATING IN-SAMPLE PREDICTIONS ---")

# 4. Predict
p_ridge = model_ridge.predict(X_ridge_val)
p_lgbm = np.clip(model_lgbm.predict(X_joined_val), -TREE_CLIP, TREE_CLIP)
p_xgb  = np.clip(model_xgb.predict(X_joined_val), -TREE_CLIP, TREE_CLIP)
p_cbt  = np.clip(model_cbt.predict(X_joined_val), -TREE_CLIP, TREE_CLIP)

# 5. Blend
raw_ensemble = (p_ridge * W_RIDGE) + (p_lgbm * W_LGBM) + (p_xgb * W_XGB) + (p_cbt * W_CBT)

# 6. Volatility Scalar
vol_slow = y_val_full.ewm(span=SLOW_SPAN, adjust=False).std()
vol_fast = y_val_full.ewm(span=FAST_SPAN, adjust=False).std()
eff_vol = np.maximum(vol_slow, vol_fast).shift(1).bfill()
vol_scalar = (0.17 / eff_vol).fillna(1.0).clip(0, MAX_LEVERAGE)

scaled_ensemble = raw_ensemble * vol_scalar.values

# 7. Hurdle
abs_sig = np.abs(scaled_ensemble)
thresh = pd.Series(abs_sig).rolling(HURDLE_WINDOW).quantile(HURDLE_PCT).shift(1).fillna(0)
mask = np.where(abs_sig >= thresh, 1.0, 0.0)

# 8. Final Sizing
final_pos = np.clip(scaled_ensemble * ALPHA * mask, 0.0, 2.0)

# 9. Score
df_sol = pd.DataFrame({'forward_returns': y_val_full, 'risk_free_rate': rf_val_full})
df_sub = pd.DataFrame({'prediction': final_pos})

res = hull_sharpe_score_debug(df_sol, df_sub)

print("\n" + "="*40)
print(f"HULL SCORE:         {res['score']:.4f}")
print("="*40)
print(f"Annualized Sharpe:  {res['sharpe']:.4f}")
print(f"Strategy Volatility:{res['strat_vol']:.2f}%")
print(f"Market Volatility:  {res['market_vol']:.2f}%")
print(f"Avg Position:       {res['avg_position']:.4f}")
print("="*40)

# 10. Plot
plt.figure(figsize=(12, 4))
plt.plot(final_pos[-300:], label='Optimized Ensemble', color='purple', alpha=0.8)
plt.title("Ensemble Position Sizing (Last 300 Days)")
plt.ylabel("Allocation (0.0 - 2.0)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Cleanup
del df_val, X_val_full, X_proc_val, X_joined_val, X_ridge_val
gc.collect()