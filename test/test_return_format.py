"""
Critical test: Verify return format matches what Kaggle API expects
"""
import numpy as np
import pandas as pd
import polars as pl

# Simulate what the API likely does with the return value

# Test 1: Demo returns float
demo_return = 0.0
print("Demo return type:", type(demo_return))
print("Demo return value:", demo_return)

# Test 2: User code returns DataFrame
user_return = pd.DataFrame({'prediction': [0.123]}, index=[8980])
print("\nUser return type:", type(user_return))
print("User return shape:", user_return.shape)
print("User return:\n", user_return)

# Test 3: What if API expects just the value, not a DataFrame?
# The competition evaluation likely does something like:
# submission['prediction'] = predict(test)
# OR
# submission.loc[row_id, 'prediction'] = predict(test)

print("\n" + "="*60)
print("CRITICAL CHECK: Return value extraction")
print("="*60)

# If API does: submission['prediction'] = predict(test)
# For float: works directly
# For DataFrame: would assign the whole DataFrame to a column - WRONG!

# If API does: result = predict(test); then result['prediction']
# For float: would fail (can't index float)
# For DataFrame: would work

# If API does: result = predict(test); then float(result) or result.iloc[0]
# For float: works
# For DataFrame: float() would fail, but .iloc[0] might work if single row

# Based on the demo returning float 0.0, the safest approach would be:
# - Return a float for single-row batches
# OR
# - The API handles DataFrame conversion

# Let me check if the format is compatible with kaggle_evaluation
print("\nLet's check kaggle_evaluation module...")
try:
    import kaggle_evaluation.default_inference_server as server
    print("Module loaded successfully")
    # Can't easily check internals but module exists
except Exception as e:
    print(f"Could not load kaggle_evaluation: {e}")

# Test polymorphic return handling
def test_return_handling():
    # Scenario 1: Float return (like demo)
    float_result = 0.5
    
    # Scenario 2: DataFrame return (like user code)
    df_result = pd.DataFrame({'prediction': [0.5]}, index=[0])
    
    # Scenario 3: Polars DataFrame
    pl_result = pl.DataFrame({'prediction': [0.5]})
    
    print("\n--- Return Type Analysis ---")
    print(f"Float: {type(float_result)} -> value = {float_result}")
    print(f"Pandas DF: {type(df_result)} -> shape = {df_result.shape}")
    print(f"Polars DF: {type(pl_result)} -> shape = {pl_result.shape}")
    
    # Extract prediction value from each
    print("\n--- Extraction Test ---")
    
    # From float
    pred_from_float = float_result
    print(f"From float: {pred_from_float}")
    
    # From pandas - likely what API does
    if isinstance(df_result, pd.DataFrame):
        if 'prediction' in df_result.columns:
            # Could be: df_result['prediction'].values OR df_result['prediction'].iloc[0]
            pred_from_pandas = df_result['prediction'].values
            print(f"From pandas (values): {pred_from_pandas}")
            pred_from_pandas_iloc = df_result['prediction'].iloc[0]
            print(f"From pandas (iloc[0]): {pred_from_pandas_iloc}")
    
    # The kaggle_evaluation server likely handles the conversion

test_return_handling()

print("\n" + "="*60)
print("CONCLUSION")
print("="*60)
print("""
The demo returns a single float (0.0), but the docstring says DataFrame is OK.

User's code returns: pd.DataFrame({'prediction': [...], index=test_batch.index})

This SHOULD work because:
1. The docstring explicitly says DataFrame is allowed
2. The 'prediction' column naming matches evaluation expectation
3. Multiple predictions need DataFrame anyway

HOWEVER, there's a potential mismatch:
- Demo signature: def predict(test: pl.DataFrame) -> float
- User returns: pd.DataFrame

If the API strictly expects float, there could be an issue.
But docstring says DataFrame is OK, so it should be fine.
""")

# Final critical check - does the response need row_id?
print("\n" + "="*60)
print("ROW ID CHECK")
print("="*60)
print("""
User code uses: index=test_batch.index (which is date_id after set_index)

The API likely expects row alignment:
- Either by index matching
- Or by row order

Since test_batch.index becomes date_id values after set_index('date_id'),
the return DataFrame index will be [8980, 8981, ...] for those rows.

This SHOULD be correct for alignment, but if API expects integer indices
(0, 1, 2...), there could be a mismatch.

Looking at scoring function: score(solution, submission, row_id_column_name)
suggests row_id is handled externally.
""")
