
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load merged dataset
data = pd.read_csv("brent_currency.csv")

data["observation_date"] = pd.to_datetime(data["observation_date"])
data = data.sort_values("observation_date").reset_index(drop=True)

# Oil price features
data["oil_lag_1"] = data["DCOILBRENTEU"].shift(1)
data["oil_lag_7"] = data["DCOILBRENTEU"].shift(7)
data["oil_lag_30"] = data["DCOILBRENTEU"].shift(30)
data["oil_MA_7"] = data["DCOILBRENTEU"].rolling(7).mean()
data["oil_MA_30"] = data["DCOILBRENTEU"].rolling(30).mean()

# Currency features
data["inr_lag_1"] = data["DEXINUS"].shift(1)
data["inr_lag_7"] = data["DEXINUS"].shift(7)
data["inr_MA_7"] = data["DEXINUS"].rolling(7).mean()

# Target: next available Brent price
data["target_next"] = data["DCOILBRENTEU"].shift(-1)

# Remove rows with missing values
data = data.dropna().reset_index(drop=True)

# Select features
features = [
    "DCOILBRENTEU",
    "oil_lag_1",
    "oil_lag_7",
    "oil_lag_30",
    "oil_MA_7",
    "oil_MA_30",
    "DEXINUS",
    "inr_lag_1",
    "inr_lag_7",
    "inr_MA_7"
]

X = data[features]
y = data["target_next"]

# Chronological train-test split
split = int(len(data) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

# Train Random Forest
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=8,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluate
print("RANDOM FOREST WITH CURRENCY")
print("MAE:", mean_absolute_error(y_test, predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
print("R2 Score:", r2_score(y_test, predictions))

# Baseline comparison
baseline_predictions = X_test["DCOILBRENTEU"]

print("\nBASELINE PERFORMANCE")
print("Baseline MAE:",
      mean_absolute_error(y_test, baseline_predictions))

# Feature importance
importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance_df)
