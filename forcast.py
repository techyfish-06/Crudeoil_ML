import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit

url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILBRENTEU"
df = pd.read_csv(url, index_col=0, parse_dates=True, na_values=".")
price = df.iloc[:, 0].dropna().resample("W-FRI").last().dropna()

log_p = np.log(price)
ret = log_p.diff()
X = pd.DataFrame({f"lag{i}": ret.shift(i) for i in range(4)})
X["vs_avg20"] = log_p - log_p.rolling(20).mean()
X["volatility"] = ret.rolling(8).std()
fx_url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXINUS"
fx = pd.read_csv(fx_url, index_col=0, parse_dates=True, na_values=".").iloc[:, 0]
fx = fx.dropna().resample("W-FRI").last()
X["usdinr_change"] = np.log(fx).diff().shift(1).reindex(X.index, method="ffill")
X = X.dropna()

rows = []
for h in range(1, 5):  # 1 to 4 weeks ahead
    y = (log_p.shift(-h) - log_p).reindex(X.index).dropna()
    Xh = X.loc[y.index]
    model_err, naive_err = [], []
    for train, test in TimeSeriesSplit(n_splits=10, gap=h).split(Xh):
        m = Ridge(alpha=1.0).fit(Xh.iloc[train], y.iloc[train])
        now = price.loc[Xh.index[test]].values
        actual = now * np.exp(y.iloc[test].values)
        model_err += list(abs(now * np.exp(m.predict(Xh.iloc[test])) - actual))
        naive_err += list(abs(now - actual))
    final = Ridge(alpha=1.0).fit(Xh, y)
    pred = price.iloc[-1] * np.exp(final.predict(X.iloc[[-1]])[0])
    low, high = price.iloc[-1] * np.exp(y.tail(260).quantile([0.1, 0.9]).values)
    rows.append([h, round(pred, 2), round(low, 2), round(high, 2),
                 round(np.mean(model_err), 2), round(np.mean(naive_err), 2)])

out = pd.DataFrame(rows, columns=["weeks_ahead", "forecast", "low", "high", "model_error", "naive_error"])
print(out)
out.to_csv("forecast.csv", index=False)