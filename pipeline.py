"""
Dehradun Traffic Intelligence — Full ML + DL Pipeline
Run this ONCE to train all models, then run app.py for the dashboard.
Usage:  python pipeline.py
"""

import pandas as pd
import numpy as np
import pickle, json, os, warnings
warnings.filterwarnings('ignore')

os.makedirs('models', exist_ok=True)

# ── 1. Load & Inspect ─────────────────────────────────────────────────────────
print("="*55)
print(" DEHRADUN TRAFFIC INTELLIGENCE — PIPELINE")
print("="*55)

df = pd.read_csv('dehradun_traffic_data.csv')
print(f"\n[DATA] Shape: {df.shape}")
print(f"[DATA] Columns: {list(df.columns)}")
print(f"[DATA] Nulls:\n{df.isnull().sum()}")

# ── 2. Feature Engineering ────────────────────────────────────────────────────
print("\n[STEP 1] Feature Engineering...")

# Classification label
df['traffic_level'] = pd.cut(
    df['Vehicles'],
    bins=[0, 120, 180, 300],
    labels=['Low', 'Medium', 'High']
)
df['traffic_level_enc'] = df['traffic_level'].map({'Low': 0, 'Medium': 1, 'High': 2})

# Cyclic hour encoding
df['hour_sin'] = np.sin(2 * np.pi * df['Hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['Hour'] / 24)

# Peak hour flag
df['is_peak'] = df['Hour'].apply(lambda h: 1 if (8 <= h <= 10 or 17 <= h <= 19) else 0)

# Location encoding
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df['location_enc'] = le.fit_transform(df['Location'])

# Synthetic date for LSTM
df['date']        = pd.date_range(start='2024-01-01', periods=len(df), freq='h')
df['day_of_week'] = df['date'].dt.dayofweek
df['is_weekend']  = (df['day_of_week'] >= 5).astype(int)

print(f"  Classes: {df['traffic_level'].value_counts().to_dict()}")

# ── 3. Prepare Features ───────────────────────────────────────────────────────
FEATURES = ['Speed', 'Hour', 'hour_sin', 'hour_cos', 'is_peak',
            'location_enc', 'day_of_week', 'is_weekend', 'Latitude', 'Longitude']

X = df[FEATURES]

from sklearn.model_selection import train_test_split

# ── 4. Regression — Random Forest ─────────────────────────────────────────────
print("\n[STEP 2] Training Random Forest Regressor...")
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

y_reg = df['Vehicles']
X_tr, X_te, y_tr, y_te = train_test_split(X, y_reg, test_size=0.2, random_state=42)

rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_tr, y_tr)
preds = rf.predict(X_te)

r2  = r2_score(y_te, preds)
mae = mean_absolute_error(y_te, preds)
print(f"  R²  = {r2:.4f}")
print(f"  MAE = {mae:.2f} vehicles")

pickle.dump(rf, open('models/rf_regressor.pkl', 'wb'))

# ── 5. Classification — XGBoost ───────────────────────────────────────────────
print("\n[STEP 3] Training XGBoost Classifier...")
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report

y_cls = df['traffic_level_enc']
X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X, y_cls, test_size=0.2, random_state=42)

xgb_model = xgb.XGBClassifier(
    n_estimators=100, max_depth=6, learning_rate=0.1,
    random_state=42, eval_metric='mlogloss'
)
xgb_model.fit(X_tr2, y_tr2)
cls_preds = xgb_model.predict(X_te2)

acc = accuracy_score(y_te2, cls_preds)
print(f"  Accuracy = {acc:.4f}")
print(classification_report(y_te2, cls_preds, target_names=['Low','Medium','High']))

pickle.dump(xgb_model, open('models/xgb_classifier.pkl', 'wb'))

# ── 6. Clustering — KMeans + DBSCAN ──────────────────────────────────────────
print("\n[STEP 4] Clustering (KMeans + DBSCAN)...")
from sklearn.cluster import KMeans, DBSCAN

coords = df[['Latitude', 'Longitude']].values

km = KMeans(n_clusters=4, random_state=42, n_init=10)
df['kmeans_cluster'] = km.fit_predict(coords)

db = DBSCAN(eps=0.002, min_samples=5)
df['dbscan_cluster'] = db.fit_predict(coords)

print(f"  KMeans clusters : {df['kmeans_cluster'].nunique()}")
print(f"  DBSCAN clusters : {df['dbscan_cluster'].nunique()} "
      f"(+noise={( df['dbscan_cluster']==-1).sum()})")

pickle.dump(km, open('models/kmeans.pkl', 'wb'))
pickle.dump(db, open('models/dbscan.pkl', 'wb'))

# ── 7. LSTM — Deep Learning ───────────────────────────────────────────────────
print("\n[STEP 5] Training LSTM Model...")
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
values = scaler.fit_transform(df[['Vehicles']].values)

SEQ_LEN = 10
X_lstm, y_lstm = [], []
for i in range(SEQ_LEN, len(values)):
    X_lstm.append(values[i - SEQ_LEN:i, 0])
    y_lstm.append(values[i, 0])

X_lstm = np.array(X_lstm).reshape(-1, SEQ_LEN, 1)
y_lstm = np.array(y_lstm)

split  = int(len(X_lstm) * 0.8)
X_ltr, X_lte = X_lstm[:split], X_lstm[split:]
y_ltr, y_lte = y_lstm[:split], y_lstm[split:]

model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(SEQ_LEN, 1)),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
es = EarlyStopping(patience=5, restore_best_weights=True)
model.fit(X_ltr, y_ltr, epochs=50, batch_size=32,
          validation_split=0.1, callbacks=[es], verbose=1)

lstm_preds = model.predict(X_lte, verbose=0)
lstm_mae   = mean_absolute_error(
    scaler.inverse_transform(y_lte.reshape(-1, 1)),
    scaler.inverse_transform(lstm_preds)
)
print(f"  LSTM MAE = {lstm_mae:.2f} vehicles")

model.save('models/lstm_model.keras')
pickle.dump(scaler, open('models/lstm_scaler.pkl', 'wb'))

# ── 8. Save everything ────────────────────────────────────────────────────────
df.to_csv('dehradun_enriched.csv', index=False)
pickle.dump(le, open('models/label_encoder.pkl', 'wb'))

metrics = {
    'regression':     {'r2': round(r2, 4), 'mae': round(mae, 2)},
    'classification': {'accuracy': round(acc, 4)},
    'lstm':           {'mae': round(float(lstm_mae), 2)}
}
json.dump(metrics, open('models/metrics.json', 'w'))

print("\n" + "="*55)
print(" ALL MODELS TRAINED & SAVED SUCCESSFULLY")
print("="*55)
print(f"\n  Regression   → R²={r2:.2%}   MAE={mae:.1f}")
print(f"  Classification → Accuracy={acc:.2%}")
print(f"  LSTM          → MAE={lstm_mae:.1f}")
print("\n  Run dashboard: streamlit run app.py")
