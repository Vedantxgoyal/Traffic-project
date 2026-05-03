# 🚦 Dehradun Traffic Intelligence
### ML + Deep Learning Pipeline | Viva-Ready Project

---

## 📁 Project Structure

```
traffic_project/
├── dehradun_traffic_data.csv      ← your original data (rename to this)
├── dehradun_enriched.csv          ← auto-generated after pipeline.py
├── pipeline.py                    ← train ALL models (run once)
├── app.py                         ← Streamlit dashboard
├── README.md
└── models/
    ├── rf_regressor.pkl           ← Random Forest
    ├── xgb_classifier.pkl         ← XGBoost
    ├── kmeans.pkl                 ← KMeans clustering
    ├── dbscan.pkl                 ← DBSCAN clustering
    ├── lstm_model.keras           ← LSTM deep learning
    ├── lstm_scaler.pkl            ← MinMaxScaler for LSTM
    ├── label_encoder.pkl          ← Location encoder
    └── metrics.json               ← All model metrics
```

---

## ⚡ Quickstart

```bash
# 1. Install dependencies
pip install scikit-learn xgboost tensorflow streamlit plotly pandas numpy

# 2. Place your CSV (rename to dehradun_traffic_data.csv)

# 3. Train all models
python pipeline.py

# 4. Launch dashboard
streamlit run app.py
```

---

## 🧠 Models

| Model | Task | Target | Metric |
|-------|------|--------|--------|
| Random Forest | Regression | Vehicle count | R² ≈ 0.66 |
| XGBoost | Classification | Low/Medium/High | Acc ≈ 66% |
| KMeans + DBSCAN | Clustering | Geo hotspots | 4 clusters |
| LSTM (64→32) | Deep Learning | Sequence forecast | MAE ≈ 29 |

---

## 🔧 Feature Engineering

| Feature | Description |
|---------|-------------|
| `traffic_level` | Low (0–120), Medium (120–180), High (180+) |
| `hour_sin/cos` | Cyclic encoding of Hour (avoids 23→0 gap) |
| `is_peak` | 1 if 8–10am or 5–7pm, else 0 |
| `location_enc` | Label-encoded Location integer |
| `day_of_week` | 0=Mon … 6=Sun (from synthetic date) |
| `is_weekend` | 1 if Sat/Sun |

---

## 💬 Viva Talking Points

**Q: Why Random Forest for regression?**
A: Handles non-linearity well, no feature scaling needed, gives feature importance.

**Q: Why XGBoost for classification?**
A: Gradient boosting with regularization — handles class imbalance better than plain decision trees.

**Q: Why KMeans AND DBSCAN?**
A: KMeans is fast and interpretable (K=4 matches 4 locations). DBSCAN finds natural density-based hotspots without needing to specify K.

**Q: Why LSTM for traffic?**
A: Traffic is temporal — LSTM captures sequential dependencies (congestion builds over time). Real deployment would use proper date-stamped data.

**Q: Why cyclic encoding for hour?**
A: Hour 23 and Hour 0 are close in reality, but numerically 23 apart. sin/cos encoding fixes this.

**Q: What is the traffic_level label?**
A: Engineered from Vehicles using domain-defined bins: <120 = Low, 120–180 = Medium, >180 = High.
