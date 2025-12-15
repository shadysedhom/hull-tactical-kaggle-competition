# Hull Tactical Market Prediction 

This repository contains my solution for the **Hull Tactical Market Prediction** competition. The objective was to predict the daily excess returns of the S&P 500 and design a trading strategy that maximizes a Volatility-Adjusted Sharpe Ratio.

Rather than treating the market as a generic time-series problem, I approached this as a quantitative research task, focusing on economic interpretability, robust risk management, and regime adaptation.

## The Challenge

Financial time-series data is notoriously noisy. The signal-to-noise ratio is extremely low, and "black box" models often overfit to historical noise rather than capturing persistent market drivers. My goal was to build a well-optimized model that prioritizes generalization over training accuracy.

## Methodology

### 1. Data Pipeline & Factor Extraction
Raw market data is rarely suitable for direct modeling. My pipeline focused on stabilizing inputs and extracting latent signals:

*   **Robust Preprocessing:** I applied Winsorization (1st/99th percentiles) to handle fat-tail outliers common in financial data, followed by Quantile Transformation to force feature distributions into a Gaussian shape, optimizing them for linear models.
*   **Dimensionality Reduction:** The dataset provided clusters of correlated features (Price, Volatility, Momentum, Sentiment, etc.). Instead of using them raw, I used **PCA (Principal Component Analysis)** to extract the dominant factor ($PC_1$) from each group. This reduced multicollinearity and noise.

> ![Feature Importance Plot Placeholder](/images/pca-factors.png)
> *Top contributing feature components from PCA reduction.*

### 2. Financial Feature Engineering
This is where domain knowledge meets data science. Instead of relying solely on the model to find patterns, I engineered interaction features based on economic theories:

*   **The Fed Model:** Interaction between Rates ($I$) and Price ($P$).
*   **Liquidity Stress:** Momentum ($M$) scaled by Volatility ($V$). High momentum is good, but high momentum in a high-volatility environment often signals a blow-off top.
*   **Behavioral Gap:** The divergence between Sentiment ($S$) and actual Market Momentum ($M$).

> ![Feature Engineering Placeholder](/images/feature-engineering.png)  
> *Combining PCA factors into formulas to model market mechanics.*

### 3. Model Selection: Signal vs. Noise
I benchmarked tree-based models (XGBoost, CatBoost) against linear models. Interestingly, **Ridge Regression (L2 Regularization)** consistently outperformed complex non-linear models in out-of-sample testing.

*   **Why Ridge?** In high-noise environments like daily stock returns, complex models tend to fit the noise. A regularized linear model enforces a prior that relationships should be simple and stable, which is often crucial for financial generalization.
*   **Regime Adaptation:** I implemented sample weighting with an exponential decay (Half-Life: 10 years). This allows the model to learn from deep history while giving more importance to the modern market regime.

### 4. Advanced Ensemble (Second Submission)
While Ridge Regression captured the primary trend, I hypothesized that subtle non-linear alpha exists in specific regimes. For my second submission, I developed a sophisticated ensemble:

*   **Diverse Architectures:** I blended a stable Linear Model (Ridge, 50% weight) with agile Tree-based models (LightGBM, XGBoost, CatBoost). I gave each tree model a different depth to make them look at the data from a different angle, so to speak.
*   **Safety Caps:** Financial markets are prone to Black Swan events. To prevent the non-linear models from hallucinating extreme returns on unseen data, I implemented a strict +/- 5% daily clipping mechanism on their raw outputs before blending.
*   **Feature Diversity:** The Ridge model was fed a strict subset of validated interaction features, while the Tree models were given access to the broader dataset to find localized patterns.

## Risk Management

Predicting returns is only half the battle; managing risk is what generates Alpha.

*   **Asymmetric Volatility Targeting:** I implemented a dynamic position sizing logic based on a volatility forecast. Crucially, I used an asymmetric lookback (30-day slow vs. 3-day fast).
    *   *Logic:* If volatility spikes suddenly (3-day > 30-day), the system deleverages immediately. If volatility drops, it scales up slowly. This acts as a "panic button" during market crashes.
*   **Dynamic Hurdle Rate:** To avoid churning on weak signals, I implemented a hurdle based on the trailing 60-day prediction distribution. The strategy essentially "sits out" the bottom 20% of low-conviction trades.

> ![Dynamic vs Static Vol Targetting ](/images/dynamic-vol-targetting.png)  
> *The effect of Dynamic Volatility Targetting on Position Weight* 

## Results

*   **Out-of-Sample Validation Sharpe (Optimized Ridge):** ~0.96
*   **Ensemble Sharpe (In-Sample Verification):** ~2.65
    *   *Note:* The high in-sample score of the ensemble demonstrates its capacity to capture market nuance, though strict regularization (both L1 and L2) was applied to ensure out-of-sample robustness. The models used common hyperparameter settings, and no tuning was applied.
*   **Volatility:** Targeted 17% volatility via dynamic sizing.

> ![Ensemble Position Sizing](/images/ensemble-pos-sizing.png)  
> *Final position sizing of the Ensemble model over the last 300 trading days, demonstrating the active risk management (spikes down to 0 allocation).*

## Repository Structure

*   `final_submission.py`: The robust Ridge Regression submission script.
*   `ensemble_submission.py`: The advanced multi-model ensemble script.
*   `notebooks/`: Research notebooks containing Exploratory Data Analysis, factor analysis, and model validation.
*   `test/`: Test files to ensure submission stability.
