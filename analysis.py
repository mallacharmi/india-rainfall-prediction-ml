# ==========================================================
# 🌧 Rainfall Prediction Project (India - ERA5 2023)
# ==========================================================

# ======================
# 1️⃣ Import Libraries
# ======================

import xarray as xr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    mean_squared_error,
    r2_score
)

# ======================
# 2️⃣ Load Dataset
# ======================

file_name = "193164a222d74b965b3c968f21b8e2ca.nc"
ds = xr.open_dataset(file_name)

print("\n========== DATASET INFO ==========")
print(ds)

# ======================
# 3️⃣ Convert Rainfall to mm
# ======================

ds["rain_mm"] = ds["tp"] * 1000

# ======================
# 4️⃣ Convert Hourly → Daily
# ======================

daily_rain = ds["rain_mm"].resample(valid_time="1D").sum()
india_daily_avg = daily_rain.mean(dim=["latitude", "longitude"])
df = india_daily_avg.to_dataframe().reset_index()

print("\n========== DAILY DATA ==========")
print(df.head())
print("Total Days:", len(df))

# ======================
# 5️⃣ Visualization
# ======================

plt.figure(figsize=(12,5))
plt.plot(df["valid_time"], df["rain_mm"])
plt.title("India Daily Average Rainfall - 2023")
plt.xlabel("Date")
plt.ylabel("Rainfall (mm)")
plt.grid(True)
plt.show()

# ======================
# 6️⃣ Create Rain / No Rain Label
# ======================

df["rain_flag"] = df["rain_mm"].apply(lambda x: 1 if x > 1 else 0)
print("\nRainy Days:", df["rain_flag"].sum())

# ======================
# 7️⃣ Feature Engineering
# ======================

df["lag_1"] = df["rain_mm"].shift(1)
df["lag_2"] = df["rain_mm"].shift(2)
df["lag_3"] = df["rain_mm"].shift(3)

df["rolling_mean_3"] = df["rain_mm"].rolling(3).mean()
df["month"] = df["valid_time"].dt.month

df = df.dropna()

print("\n========== DATA WITH FEATURES ==========")
print(df.head())

# ======================
# 8️⃣ Prepare ML Data
# ======================

X = df[["lag_1", "lag_2", "lag_3", "rolling_mean_3", "month"]]
y = df["rain_flag"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==========================================================
# 🔟 CLASSIFICATION MODELS
# ==========================================================

# ======================
# Logistic Regression
# ======================

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
log_pred = log_model.predict(X_test)

log_acc = accuracy_score(y_test, log_pred)

# ======================
# Random Forest
# ======================

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

rf_acc = accuracy_score(y_test, rf_pred)

# ======================
# Decision Tree
# ======================

dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)

dt_acc = accuracy_score(y_test, dt_pred)

# ======================
# Model Comparison
# ======================

print("\n========== MODEL COMPARISON ==========")
print("Logistic Regression Accuracy:", log_acc)
print("Random Forest Accuracy:", rf_acc)
print("Decision Tree Accuracy:", dt_acc)

print("\nConfusion Matrix (Random Forest):")
print(confusion_matrix(y_test, rf_pred))

print("\nClassification Report (Random Forest):")
print(classification_report(y_test, rf_pred))

# ======================
# Cross Validation
# ======================

cv_scores = cross_val_score(rf_model, X, y, cv=5)
print("\nCross Validation Scores:", cv_scores)
print("Average CV Score:", cv_scores.mean())

# ======================
# ROC Curve (Logistic)
# ======================

y_prob = log_model.predict_proba(X_test)[:,1]
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label="ROC Curve (AUC = %0.2f)" % roc_auc)
plt.plot([0,1], [0,1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression")
plt.legend()
plt.show()

# ==========================================================
# 🌧 REGRESSION MODEL (Predict Rainfall Amount)
# ==========================================================

y_reg = df["rain_mm"]

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

reg_model = RandomForestRegressor(n_estimators=100, random_state=42)
reg_model.fit(X_train_r, y_train_r)

y_reg_pred = reg_model.predict(X_test_r)

print("\n========== REGRESSION MODEL ==========")
print("R2 Score:", r2_score(y_test_r, y_reg_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test_r, y_reg_pred)))

# ======================
# Feature Importance (RF)
# ======================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

print("\n========== FEATURE IMPORTANCE ==========")
print(importance.sort_values(by="Importance", ascending=False))

print("\n🎉 PROJECT COMPLETED SUCCESSFULLY 🎉")