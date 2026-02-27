# 🌧 India Rainfall Prediction using ERA5 Climate Data (2023)

---

## 📌 Project Overview

This project analyzes and predicts daily rainfall across India using real climate data from the ERA5 dataset provided by the Copernicus Climate Data Store (ECMWF).

The system performs:

- 🌦 Rain / No Rain Classification
- 🌧 Rainfall Amount Prediction (Regression)
- 📊 Time Series Feature Engineering
- 🤖 Multiple Machine Learning Model Comparison
- 📈 ROC Curve & Model Evaluation
- 🔎 Feature Importance Analysis

This is an end-to-end machine learning pipeline built using real-world climate data.

---

## 🌍 Dataset Information

- **Source:** ERA5 Reanalysis Dataset
- **Provider:** ECMWF (European Centre for Medium-Range Weather Forecasts)
- **Platform:** Copernicus Climate Data Store
- **Variable Used:** Total Precipitation (`tp`)
- **Year Used:** 2023
- **Data Format:** NetCDF (.nc)
- **Original Size:** ~480MB
- **Temporal Resolution:** Hourly
- **Spatial Coverage:** India region

---

## ⚙️ Data Processing Workflow

1. Load NetCDF dataset using `xarray`
2. Convert precipitation from meters to millimeters
3. Aggregate hourly rainfall into daily totals
4. Compute India-wide spatial average (latitude & longitude mean)
5. Convert to structured pandas DataFrame

---

## 🧠 Feature Engineering

The following time-series features were created:

- `lag_1` → Previous day rainfall
- `lag_2` → Rainfall 2 days before
- `lag_3` → Rainfall 3 days before
- `rolling_mean_3` → 3-day moving average
- `month` → Seasonal indicator

### Target Variables

- `rain_flag`
  - 1 → Rain (> 1 mm)
  - 0 → No Rain (≤ 1 mm)
- `rain_mm` → Actual rainfall amount (for regression)

---

## 🤖 Machine Learning Models Used

### Classification Models (Rain / No Rain)

- Logistic Regression
- Random Forest Classifier
- Decision Tree Classifier

### Regression Model (Rainfall Amount Prediction)

- Random Forest Regressor

---

## 📊 Model Performance

### 🌦 Classification (Random Forest)

- Accuracy: ~97%
- Precision: ~0.98
- Recall: ~0.98
- F1 Score: ~0.98
- Cross Validation Score: ~0.92
- ROC AUC Score: ~0.99

### 🌧 Regression (Rainfall Amount)

- R² Score: ~0.96
- RMSE: ~0.55 mm

---

## 📈 Visualizations Included

- Daily rainfall time series plot
- ROC Curve (Logistic Regression)
- Feature Importance chart

---

## 🛠 Technologies Used

- Python 3.12
- xarray
- netCDF4
- pandas
- NumPy
- matplotlib
- scikit-learn

---

## 📂 Project Structure

```
rainfall_prediction/
│
├── analysis.py
├── README.md
├── 193164a222d74b965b3c968f21b8e2ca.nc
└── requirements.txt (optional)
```

---

## 🚀 How to Run the Project

### 1️⃣ Install Dependencies

Using Conda:

```bash
conda install -c conda-forge xarray netcdf4 seaborn scikit-learn matplotlib pandas numpy
```

Or using pip:

```bash
pip install xarray netCDF4 pandas matplotlib scikit-learn numpy
```

---

### 2️⃣ Run the Script

```bash
python analysis.py
```

The script will:

- Load the dataset
- Process rainfall data
- Train ML models
- Display evaluation metrics
- Generate visualizations

---

## 🎯 Key Learning Outcomes

- Handling large-scale climate datasets (NetCDF format)
- Time-series data aggregation and transformation
- Feature engineering for temporal ML problems
- Classification & Regression modeling
- Cross-validation techniques
- ROC Curve and performance evaluation
- Feature importance interpretation

---

## 🔮 Future Enhancements

- TimeSeriesSplit validation
- XGBoost integration
- SHAP explainability
- 7-day rainfall forecasting
- Web deployment using Streamlit or Flask

---

## 👩‍💻 Author

**Malla Charmi**  
B.Tech Student  
Aditya University

---

## 📜 License

This project uses ERA5 data under the Copernicus Climate Data Store license.
