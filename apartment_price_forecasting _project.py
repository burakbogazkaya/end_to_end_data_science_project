import pandas as pd
import matplotlib.pyplot as plt

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

#load GREIX files

munich = pd.read_excel("data/GREIX_Munich.xlsx", header=0)
frankfurt = pd.read_excel("data/GREIX_Frankfurt.xlsx", header=0)
cologne = pd.read_excel("data/GREIX_Cologne.xlsx", header=0)

for name, df in [("MUNICH", munich), ("FRANKFURT", frankfurt), ("COLOGNE", cologne)]:
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)
    print(df)
    print("\nShape (rows, columns):", df.shape)
    print("\nColumns:", df.columns.tolist())
    print("\nData types:\n", df.dtypes)
    print("\nMissing values per column:\n", df.isna().sum())

# merge + data quality checks

munich_c = munich[["year", "Munich (Apartment)"]].rename(columns={"Munich (Apartment)": "Munich"})
frankfurt_c = frankfurt[["year", "Frankfurt (Apartment)"]].rename(columns={"Frankfurt (Apartment)": "Frankfurt"})
cologne_c = cologne[["year", "Cologne (Apartment)"]].rename(columns={"Cologne (Apartment)": "Cologne"})

prices = munich_c.merge(frankfurt_c, on="year").merge(cologne_c, on="year")

print("\n" + "=" * 60)
print("MERGED DATA")
print("=" * 60)
print(prices)
print("\nShape (rows, columns):", prices.shape)

print("\nDuplicate rows:", prices.duplicated().sum())
print("Duplicate years:", prices["year"].duplicated().sum())

expected_years = set(range(2013, 2026))
missing_years = expected_years - set(prices["year"])
print("Missing years:", sorted(missing_years) if missing_years else "none")

print("\nMissing values:\n", prices.isna().sum())

print("\nDescriptive statistics:")
print(prices.drop(columns="year").describe().round(1))

#exploration

cities = ["Munich", "Frankfurt", "Cologne"]

growth = prices.copy()
for city in cities:
    growth[city] = prices[city].pct_change() * 100

print("\nYearly % change:")
print(growth.round(1))

plt.figure(figsize=(9, 5))
for city in cities:
    plt.plot(prices["year"], prices[city], marker="o", label=city)

plt.title("Apartment purchase prices (nominal), 2013–2025")
plt.xlabel("Year")
plt.ylabel("€ per m²")
plt.xticks(prices["year"])
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("prices_2013_2025.png", dpi=300)
plt.show()

#interest rate

rates = pd.read_csv("data/interest_rate.csv",
                    sep=";", skiprows=9, header=None,
                    usecols=[0, 1], names=["month", "interest_rate"])

rates["month"] = pd.to_datetime(rates["month"], format="%Y-%m", errors="coerce")
rates["interest_rate"] = pd.to_numeric(rates["interest_rate"].astype(str).str.replace(",", "."),
                                       errors="coerce")
rates = rates.dropna()

rates["year"] = rates["month"].dt.year
rates_yearly = rates.groupby("year")["interest_rate"].mean().round(2).reset_index()

rates_yearly = rates_yearly[(rates_yearly["year"] >= 2014) & (rates_yearly["year"] <= 2025)]

print("\n" + "=" * 60)
print("INTEREST RATE (yearly average, %)")
print("=" * 60)
print(rates_yearly)
print("\nShape:", rates_yearly.shape)
print("Missing values:", rates_yearly.isna().sum().sum())

#long format + lagged interest rate

data = prices.melt(id_vars="year", var_name="city", value_name="price")

rates_lag = rates_yearly.copy()
rates_lag["year"] = rates_lag["year"] + 1
rates_lag = rates_lag.rename(columns={"interest_rate": "interest_rate_lag1"})

#merge the lagged interest rate on year
data = data.merge(rates_lag, on="year", how="left")
data = data.sort_values(["city", "year"]).reset_index(drop=True)

print("\n" + "=" * 60)
print("MODEL DATA (long format)")
print("=" * 60)
print(data)
print("\nShape:", data.shape)
print("Missing values:\n", data.isna().sum())

#growth lag

#1.this year's growth, per city (in %)
data["growth"] = data.groupby("city")["price"].pct_change() * 100

#2.shift by one year, so each row gets LAST year's growth
data["growth_lag1"] = data.groupby("city")["growth"].shift(1).round(1)

#3.remove this year's growth: it's calculated from this year's price,
#which is the target, so the model must never see it
data = data.drop(columns="growth")

#last year's price per city (used by the baselines and approach B)
data["price_lag1"] = data.groupby("city")["price"].shift(1)

#4.keep only the project window 2015–2025
data = data[data["year"] >= 2015].reset_index(drop=True)

print("\n" + "=" * 60)
print("MODEL DATA with growth_lag1 (2015–2025)")
print("=" * 60)
print(data)
print("\nShape:", data.shape)
print("Missing values:\n", data.isna().sum())

#population
pop_raw = pd.read_excel("data/population.xlsx", header=None)

city_codes = {"09162": "Munich", "06412": "Frankfurt", "05315": "Cologne"}
date_row = pop_raw.iloc[4]     # row with the dates (31.12.2025, ...)
type_row = pop_raw.iloc[5]     # row with Insgesamt / männlich / weiblich

#1.keep only the "Insgesamt" (total) columns
total_cols = [c for c in pop_raw.columns if type_row[c] == "Insgesamt"]

#2.keep only the rows of our three cities
codes = pop_raw[0].astype(str).str.strip().str.zfill(5)
city_rows = pop_raw[codes.isin(city_codes.keys())]

#3.build a long table: city, year, population
records = []
for _, row in city_rows.iterrows():
    city = city_codes[str(row[0]).strip().zfill(5)]
    for c in total_cols:
        year = int(str(date_row[c])[-4:])          # "31.12.2025" -> 2025
        records.append({"city": city, "year": year, "population": int(row[c])})
pop = pd.DataFrame(records).sort_values(["city", "year"]).reset_index(drop=True)

print("\n" + "=" * 60)
print("POPULATION (raw)")
print("=" * 60)
print(pop.pivot(index="year", columns="city", values="population"))

#4.scale 2014-2021 to the new census level
factors = {}
for city in pop["city"].unique():
    p2021 = pop.loc[(pop["city"] == city) & (pop["year"] == 2021), "population"].iloc[0]
    p2022 = pop.loc[(pop["city"] == city) & (pop["year"] == 2022), "population"].iloc[0]
    factors[city] = p2022 / p2021
print("\nCensus adjustment factors:", {k: round(v, 4) for k, v in factors.items()})

old = pop["year"] <= 2021
pop.loc[old, "population"] = (pop.loc[old, "population"] * pop.loc[old, "city"].map(factors)).round().astype(int)

print("\nPOPULATION (adjusted)")
print(pop.pivot(index="year", columns="city", values="population"))

#5.lag by one year and merge into the model data
pop_lag = pop.copy()
pop_lag["year"] = pop_lag["year"] + 1
pop_lag = pop_lag.rename(columns={"population": "population_lag1"})

data = data.merge(pop_lag, on=["city", "year"], how="left")

print("\n" + "=" * 60)
print("FINAL MODEL DATA")
print("=" * 60)
print(data)
print("\nShape:", data.shape)
print("Missing values:\n", data.isna().sum())

#save + split

#1.save the final table, so the modelling can start from a clean file
data.to_csv("model_data.csv", index=False)
print("\nSaved model_data.csv")

#2.turn "city" into 0/1 columns (one-hot encoding)
model_df = pd.get_dummies(data, columns=["city"], drop_first=True, dtype=int)

features = ["interest_rate_lag1", "growth_lag1", "population_lag1", "city_Frankfurt", "city_Munich"]
print("\nFeatures:", features)

#3.split by time
train = model_df[model_df["year"] <= 2023]   # 2015–2023: the model learns
val   = model_df[model_df["year"] == 2024]   # 2024: choose the best model
test  = model_df[model_df["year"] == 2025]   # 2025: final prediction vs real prices

X_train, y_train = train[features], train["price"]
X_val,   y_val   = val[features],   val["price"]
X_test,  y_test  = test[features],  test["price"]

print("\nRows per set:")
print("Train (2015–2023):", len(train))
print("Validation (2024):", len(val))
print("Test (2025):      ", len(test))

print("\nTest set (2025):")
print(test)

#baselines - evaluated on 2024
def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    print(f"{name:<22} MAE: {mae:7.1f}   RMSE: {rmse:7.1f}   MAPE: {mape:5.2f}%")
    return {"model": name, "MAE": mae, "RMSE": rmse, "MAPE": mape}

val_rows = data[data["year"] == 2024]

results = []
print("\n" + "=" * 60)
print("BASELINES on validation year 2024")
print("=" * 60)

#1.average - one number for everything
avg_pred = np.full(len(y_val), y_train.mean())
results.append(evaluate("Average", y_val, avg_pred))

#2.last year - 2024 = 2023
last_pred = val_rows["price_lag1"].values
results.append(evaluate("Last year", y_val, last_pred))

#3.trend - 2024 = 2023 × (1 + 2023 growth)
trend_pred = val_rows["price_lag1"].values * (1 + val_rows["growth_lag1"].values / 100)
results.append(evaluate("Trend", y_val, trend_pred))

print("\nPredictions vs real (2024):")
print(pd.DataFrame({
    "city": val_rows["city"].values,
    "real": y_val.values,
    "average": avg_pred.round(0),
    "last_year": last_pred,
    "trend": trend_pred.round(0),
}))

#models evaluated on 2024
def make_models():
    return {
        "Linear Regression": LinearRegression(),
        "Ridge (alpha=10)":  Ridge(alpha=10),
        "Ridge (alpha=100)": Ridge(alpha=100),
        "Lasso (alpha=1)":   Lasso(alpha=1, max_iter=100000),
        "Lasso (alpha=5)":   Lasso(alpha=5, max_iter=100000),
        "KNN (k=3)":         KNeighborsRegressor(n_neighbors=3),
        "KNN (k=5)":         KNeighborsRegressor(n_neighbors=5),
    }

#approach A - predict the price directly
print("\n" + "=" * 60)
print("A: predict the PRICE directly (2024)")
print("=" * 60)
for name, model in make_models().items():
    pipe = make_pipeline(StandardScaler(), model)   # scaler learns from training data only
    pipe.fit(X_train, y_train)
    results.append(evaluate("A: " + name, y_val, pipe.predict(X_val)))

#approach B - predict the % CHANGE, then turn it into a price
growth_train = (train["price"] / train["price_lag1"] - 1) * 100

print("\n" + "=" * 60)
print("B: predict the % CHANGE, then convert to price (2024)")
print("=" * 60)
for name, model in make_models().items():
    pipe = make_pipeline(StandardScaler(), model)
    pipe.fit(X_train, growth_train)
    pred_price = val["price_lag1"].values * (1 + pipe.predict(X_val) / 100)
    results.append(evaluate("B: " + name, y_val, pred_price))

#comparison table - best first
print("\n" + "=" * 60)
print("ALL RESULTS on 2024 (sorted by MAPE)")
print("=" * 60)
print(pd.DataFrame(results).sort_values("MAPE").round(2).to_string(index=False))

#what did the models learn? + test without population

# 1. Look inside the approach-B models: the weight of each feature
print("\n" + "=" * 60)
print("WEIGHTS of each feature (approach B, scaled features)")
print("=" * 60)
for name in ["Linear Regression", "Ridge (alpha=100)", "Lasso (alpha=1)", "Lasso (alpha=5)"]:
    pipe = make_pipeline(StandardScaler(), make_models()[name])
    pipe.fit(X_train, growth_train)
    weights = pd.Series(pipe[-1].coef_, index=features).round(2)
    print(f"\n{name}  (average growth = {pipe[-1].intercept_:.2f}%)")
    print(weights.to_string())
    print("Predicted 2024 growth %:", pipe.predict(X_val).round(1))

print("\nReal 2024 growth %:", ((val["price"] / val["price_lag1"] - 1) * 100).round(1).values)

#same models without population
features_no_pop = ["interest_rate_lag1", "growth_lag1", "city_Frankfurt", "city_Munich"]

print("\n" + "=" * 60)
print("B WITHOUT population (2024)")
print("=" * 60)
for name, model in make_models().items():
    pipe = make_pipeline(StandardScaler(), model)
    pipe.fit(train[features_no_pop], growth_train)
    pred_price = val["price_lag1"].values * (1 + pipe.predict(val[features_no_pop]) / 100)
    evaluate("B no pop: " + name, y_val, pred_price)

#final test on 2025
#models chosen on 2024 BEFORE looking at 2025. population dropped (see population test above).
final_features = ["interest_rate_lag1", "growth_lag1", "city_Frankfurt", "city_Munich"]

#retrain on everything up to 2024
train_full  = model_df[model_df["year"] <= 2024]
growth_full = (train_full["price"] / train_full["price_lag1"] - 1) * 100

print("\n" + "=" * 60)
print("FINAL TEST on 2025 (trained on 2015–2024)")
print("=" * 60)

final_results = []

#baselines
final_results.append(evaluate("Baseline: Average", y_test,
                              np.full(len(y_test), train_full["price"].mean())))
final_results.append(evaluate("Baseline: Last year", y_test, test["price_lag1"].values))
final_results.append(evaluate("Baseline: Trend", y_test,
                              test["price_lag1"].values * (1 + test["growth_lag1"].values / 100)))

#models (approach B: predict the % change, then convert to price)
pred_table = pd.DataFrame({
    "city": data[data["year"] == 2025]["city"].values,
    "real": y_test.values,
    "last_year": test["price_lag1"].values,
})

final_models = {
    "Ridge (alpha=100)": Ridge(alpha=100),
    "Lasso (alpha=5)":   Lasso(alpha=5, max_iter=100000),
    "Lasso (alpha=1)":   Lasso(alpha=1, max_iter=100000),
}
for name, model in final_models.items():
    pipe = make_pipeline(StandardScaler(), model)
    pipe.fit(train_full[final_features], growth_full)
    pred = test["price_lag1"].values * (1 + pipe.predict(test[final_features]) / 100)
    final_results.append(evaluate(name, y_test, pred))
    pred_table[name] = pred.round(0)

print("\nPredictions vs real (2025):")
print(pred_table.to_string(index=False))

print("\nFINAL RESULTS 2025 (sorted by MAPE):")
print(pd.DataFrame(final_results).sort_values("MAPE").round(2).to_string(index=False))

#results chart (real vs predicted 2025)
cities = pred_table["city"]
real = pred_table["real"]
pred = pred_table["Ridge (alpha=100)"]

x = np.arange(len(cities))
width = 0.36

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.bar(x - width / 2 - 0.01, real, width, color="#257de0", label="Real price 2025")
ax.bar(x + width / 2 + 0.01, pred, width, color="#f47230", label="Our prediction (Ridge)")

# Value on top of each bar
for i in range(len(cities)):
    ax.text(x[i] - width / 2 - 0.01, real[i] + 120, f"€{real[i]:,.0f}", ha="center", fontsize=11)
    ax.text(x[i] + width / 2 + 0.01, pred[i] + 120, f"€{pred[i]:,.0f}", ha="center", fontsize=11)

# City name + error under each pair of bars
error = pred - real
labels = [f"{c}\nerror: {e:+,.0f} € ({e / r * 100:+.1f}%)" for c, e, r in zip(cities, error, real)]
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=11)

mae = error.abs().mean()
mape = (error.abs() / real).mean() * 100
ax.set_title(f"2025: real apartment prices vs our prediction\nAverage error: €{mae:,.0f} per m² ({mape:.2f}%)",
             fontsize=14, loc="left")
ax.set_ylabel("€ per m²")
ax.set_ylim(0, real.max() * 1.15)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
ax.set_axisbelow(True)
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, loc="upper left", fontsize=11)

plt.tight_layout()
plt.savefig("results_2025.png", dpi=300)
plt.show()

#recovery after the 2023 drop (RQ3)
rows = []
for city in cities:
    s = prices.set_index("year")[city]          # price per year for this city

    peak_year = s.idxmax()                      # year with the highest price
    after_peak = s[s.index > peak_year]
    low_year = after_peak.idxmin()              # lowest price after the peak

    rows.append({
        "city": city,
        "peak_year": peak_year,
        "peak": s[peak_year],
        "low_year": low_year,
        "low": s[low_year],
        "drop_from_peak_%": round((s[low_year] / s[peak_year] - 1) * 100, 1),
        "price_2025": s[2025],
        "recovery_from_low_%": round((s[2025] / s[low_year] - 1) * 100, 1),
        "distance_to_peak_2025_%": round((s[2025] / s[peak_year] - 1) * 100, 1),
    })

recovery = pd.DataFrame(rows)

print("\n" + "=" * 60)
print("RECOVERY AFTER THE DROP (RQ3)")
print("=" * 60)
print(recovery.to_string(index=False))