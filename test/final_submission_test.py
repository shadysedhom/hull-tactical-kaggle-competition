# ===============================================
# --- VALIDATION BLOCK: SANITY CHECK ---
# ===============================================
import matplotlib.pyplot as plt

def hull_sharpe_score_debug(df_solution, df_submission):
    """
    Calculates the Official Hull Metric and returns components for debugging.
    """
    temp = df_solution.copy()
    temp['position'] = df_submission['prediction'].values

    # 1. Strategy Returns
    temp['strategy_returns'] = temp['risk_free_rate'] * (1 - temp['position']) + \
                               temp['position'] * temp['forward_returns']

    # 2. Geometric Mean Excess Return
    strategy_excess_returns = temp['strategy_returns'] - temp['risk_free_rate']
    strategy_excess_cumulative = (1 + strategy_excess_returns).prod()
    strat_mean_excess = (strategy_excess_cumulative) ** (1 / len(temp)) - 1

    # 3. Strategy Volatility
    strat_std = temp['strategy_returns'].std()
    trading_days = 252
    
    if strat_std == 0: return {'score': 0}

    ann_sharpe = (strat_mean_excess / strat_std) * np.sqrt(trading_days)
    strat_vol_pct = strat_std * np.sqrt(trading_days) * 100

    # 4. Market Metrics
    market_excess_returns = temp['forward_returns'] - temp['risk_free_rate']
    market_excess_cumulative = (1 + market_excess_returns).prod()
    market_mean_excess = (market_excess_cumulative) ** (1 / len(temp)) - 1
    market_std = temp['forward_returns'].std()
    market_vol_pct = market_std * np.sqrt(trading_days) * 100

    # 5. Penalties
    excess_vol = max(0, (strat_vol_pct / market_vol_pct) - 1.2) if market_vol_pct > 0 else 0
    vol_penalty = 1 + excess_vol
    
    return_gap = max(0, (market_mean_excess - strat_mean_excess) * 100 * trading_days)
    return_penalty = 1 + (return_gap**2) / 100

    score = ann_sharpe / (vol_penalty * return_penalty)

    return {
        'score': score,
        'sharpe': ann_sharpe,
        'strat_vol': strat_vol_pct,
        'market_vol': market_vol_pct,
        'vol_penalty': vol_penalty,
        'return_penalty': return_penalty,
        'avg_position': temp['position'].mean()
    }

print("\n--- RUNNING SANITY CHECK (IN-SAMPLE) ---")

# 1. Reconstruct Signals Vectorized (Fast)
# We use the X_final from the previous block which was used to fit the model
print("1. Generating Predictions...")
raw_preds = model.predict(X_final)

# 2. Calculate Volatility Scalar (Match Colab Logic: 0.17 / Daily)
print("2. Applying Asymmetric Volatility (30d/3d)...")
vol_slow = y_full.ewm(span=SLOW_SPAN, adjust=False).std()
vol_fast = y_full.ewm(span=FAST_SPAN, adjust=False).std()
eff_vol = np.maximum(vol_slow, vol_fast).shift(1).fillna(method='bfill')

# CRITICAL: No Sqrt(252) here, matching your Colab fix
vol_scalar = (TARGET_VOL / eff_vol).fillna(1.0).clip(0, MAX_LEVERAGE)
scaled_preds = raw_preds * vol_scalar.values

# 3. Apply Hurdle (Rolling Window)
print(f"3. Applying Hurdle (Window={HURDLE_WINDOW}, Pct={HURDLE_PCT})...")
pred_series = pd.Series(np.abs(scaled_preds), index=df.index)
thresh = pred_series.rolling(HURDLE_WINDOW).quantile(HURDLE_PCT).shift(1).fillna(0)
mask = np.where(pred_series >= thresh, 1.0, 0.0)

# 4. Final Sizing
print(f"4. Applying Global Alpha ({ALPHA})...")
final_pos = scaled_preds * ALPHA * mask
final_pos = np.clip(final_pos, 0.0, 2.0)

# 5. Score
print("5. Calculating Hull Metrics...")
df_sol = pd.DataFrame({
    'forward_returns': y_full,
    'risk_free_rate': rf_full
})
df_sub = pd.DataFrame({'prediction': final_pos})

res = hull_sharpe_score_debug(df_sol, df_sub)

print("\n" + "="*40)
print(f"HULL SCORE:         {res['score']:.4f}")
print("="*40)
print(f"Annualized Sharpe:  {res['sharpe']:.4f}")
print(f"Strategy Volatility:{res['strat_vol']:.2f}%")
print(f"Market Volatility:  {res['market_vol']:.2f}%")
print(f"Avg Position:       {res['avg_position']:.4f}")
print(f"Vol Penalty:        {res['vol_penalty']:.4f}")
print(f"Return Penalty:     {res['return_penalty']:.4f}")
print("="*40)

# 6. Plot
plt.figure(figsize=(12, 4))
plt.plot(final_pos[-300:], label='Final Position', alpha=0.8)
plt.title("Position Sizing (Last 300 Days)")
plt.ylabel("Allocation (0.0 - 2.0)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()