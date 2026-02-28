"""
Game Win Predictor - ML Model Training
Predicts whether a player will WIN or LOSE based on in-game stats.
Dataset: Synthetic gaming data (FPS/Battle Royale style)
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
import os

# ─────────────────────────────────────────────
# 1. Generate Synthetic Gaming Dataset
# ─────────────────────────────────────────────
np.random.seed(42)
N = 5000

kills        = np.random.poisson(lam=6, size=N)
deaths       = np.random.poisson(lam=4, size=N)
assists      = np.random.poisson(lam=5, size=N)
headshot_pct = np.clip(np.random.normal(0.35, 0.15, N), 0, 1)
damage_dealt = kills * np.random.uniform(80, 200, N) + np.random.normal(0, 50, N)
damage_taken = deaths * np.random.uniform(80, 180, N) + np.random.normal(0, 50, N)
match_time   = np.random.uniform(5, 35, N)          # minutes
accuracy     = np.clip(np.random.normal(0.40, 0.12, N), 0.05, 0.95)
healing_done = np.random.exponential(scale=100, size=N)
mvp_score    = kills * 1.5 + assists * 0.5 - deaths * 0.8 + headshot_pct * 10

# Label: win if mvp_score is above median + noise
threshold = np.median(mvp_score)
noise     = np.random.normal(0, 2, N)
win       = ((mvp_score + noise) > threshold).astype(int)

df = pd.DataFrame({
    "kills":        kills,
    "deaths":       deaths,
    "assists":      assists,
    "headshot_pct": headshot_pct.round(3),
    "damage_dealt": damage_dealt.round(1),
    "damage_taken": damage_taken.round(1),
    "match_time":   match_time.round(2),
    "accuracy":     accuracy.round(3),
    "healing_done": healing_done.round(1),
    "mvp_score":    mvp_score.round(2),
    "win":          win
})

os.makedirs("data", exist_ok=True)
df.to_csv("data/gaming_data.csv", index=False)
print(f"✅ Dataset created: {len(df)} rows | Win rate: {win.mean():.2%}")

# ─────────────────────────────────────────────
# 2. Prepare Features
# ─────────────────────────────────────────────
FEATURES = ["kills", "deaths", "assists", "headshot_pct",
            "damage_dealt", "damage_taken", "match_time",
            "accuracy", "healing_done"]

X = df[FEATURES]
y = df["win"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ─────────────────────────────────────────────
# 3. Train Random Forest Classifier
# ─────────────────────────────────────────────
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train_scaled, y_train)

# ─────────────────────────────────────────────
# 4. Evaluate
# ─────────────────────────────────────────────
y_pred = model.predict(X_test_scaled)
acc    = accuracy_score(y_test, y_pred)

print(f"\n📊 Model Accuracy: {acc:.4f} ({acc*100:.2f}%)")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Lose", "Win"]))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Feature importances
importances = pd.Series(model.feature_importances_, index=FEATURES)
print("\n🔍 Feature Importances:")
print(importances.sort_values(ascending=False).to_string())

# ─────────────────────────────────────────────
# 5. Save Model & Scaler
# ─────────────────────────────────────────────
os.makedirs("model", exist_ok=True)
joblib.dump(model,  "model/game_predictor.pkl")
joblib.dump(scaler, "model/scaler.pkl")
print("\n✅ Model saved → model/game_predictor.pkl")
print("✅ Scaler saved → model/scaler.pkl")
