import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import make_column_transformer, TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("House_Rent_Dataset.csv").drop_duplicates()

# "1 out of 3" -> floor = 1, total_floors = 3
parts = df["Floor"].str.split(" out of ", expand=True)
df["floor_no"] = pd.to_numeric(parts[0].replace(
    {"Ground": "0", "Upper Basement": "-1", "Lower Basement": "-2"}), errors="coerce")
df["total_floors"] = pd.to_numeric(parts[1], errors="coerce")

num = ["BHK", "Size", "Bathroom", "floor_no", "total_floors"]
cat = ["Area Type", "Area Locality", "City", "Furnishing Status", "Tenant Preferred"]
X, y = df[num + cat], df["Rent"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

prep = make_column_transformer(
    (SimpleImputer(strategy="median"), num),
    (OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10), cat),
    sparse_threshold=0)

def build(model):   # log transform, because a few rents are very high
    return TransformedTargetRegressor(
        make_pipeline(prep, model), func=np.log1p, inverse_func=np.expm1)

models = {
    "Ridge": build(Ridge()),
    "Forest": build(RandomForestRegressor(random_state=42, n_jobs=-1)),
    "Boosting": build(HistGradientBoostingRegressor(random_state=42)),
}
scores = {}
for name, m in models.items():
    scores[name] = -cross_val_score(m, X_train, y_train, cv=5,
                                    scoring="neg_mean_absolute_error").mean()
    print(name, "MAE:", round(scores[name]))

best = models[min(scores, key=scores.get)].fit(X_train, y_train)
pred = best.predict(X_test)
print("Test MAE:", round(mean_absolute_error(y_test, pred)))
print("Test R2:", round(r2_score(y_test, pred), 3))

joblib.dump(best, "rent_model.pkl")

# Baseline: predict the median rent of each city
medians = y_train.groupby(X_train["City"]).median()
base_pred = X_test["City"].map(medians)
base_mae = mean_absolute_error(y_test, base_pred)
print("Baseline MAE:", round(base_mae))
print("Improvement %:", round((base_mae - mean_absolute_error(y_test, pred)) / base_mae * 100, 1))

# Error by city
result = X_test[["City"]].copy()
result["actual"] = y_test
result["error"] = (y_test - pred).abs()
summary = result.groupby("City")[["actual", "error"]].median()
summary["error_%"] = summary["error"] / summary["actual"] * 100
print(summary.round(1))