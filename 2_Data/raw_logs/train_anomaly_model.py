import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# --- Configuration ---
TRAIN_PATH = ''
TEST_PATH = 'test_cleaned.csv'
MODEL_PATH = 'anomaly_detector_rf.pkl'

# --- 1. Load Data ---
print("⏳ Loading datasets...")
try:
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
except FileNotFoundError:
    print("❌ Error: CSV files not found. Did you run the 'clean_nsl_kdd.py' script?")
    exit()

print(f"   Train Rows: {len(train_df)}")
print(f"   Test Rows:  {len(test_df)}")

# --- 2. Data Preprocessing ---
print("⚙️  Preprocessing data...")

# A. Handle Categorical Columns (Protocol, Service, Flag)
# We need to encode 'tcp' -> 1, 'udp' -> 2, etc.
categorical_cols = ['protocol_type', 'service', 'flag']

# We combine train+test temp to ensure the Encoder sees ALL possible categories
combined = pd.concat([train_df[categorical_cols], test_df[categorical_cols]])

for col in categorical_cols:
    le = LabelEncoder()
    le.fit(combined[col])
    train_df[col] = le.transform(train_df[col])
    test_df[col] = le.transform(test_df[col])
    # Save the encoder if you want to use this model in real-time later
    joblib.dump(le, f'encoder_{col}.pkl')

# B. Create Target Label (Binary Classification)
# 'normal' = 0, 'attack' (anything else) = 1
def make_binary(label):
    if label == 'normal':
        return 0
    else:
        return 1

train_df['target'] = train_df['label'].apply(make_binary)
test_df['target'] = test_df['label'].apply(make_binary)

# Drop the original text label
X_train = train_df.drop(['label', 'target'], axis=1)
y_train = train_df['target']

X_test = test_df.drop(['label', 'target'], axis=1)
y_test = test_df['target']

# --- 3. Feature Scaling (Optional for Random Forest, but good practice) ---
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --- 4. Train Model ---
print("🧠 Training Random Forest Model (this may take a minute)...")
clf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1)
clf.fit(X_train, y_train)

# --- 5. Evaluation ---
print("✅ Training Complete. Evaluating...")
y_pred = clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n🎯 Model Accuracy: {accuracy * 100:.2f}%")

print("\n📊 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("(Rows: Actual, Cols: Predicted | [TN, FP] / [FN, TP])")

print("\n📑 Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Normal', 'Anomaly']))

# --- 6. Save Model ---
joblib.dump(clf, MODEL_PATH)
joblib.dump(scaler, 'scaler.pkl')
print(f"\n💾 Model saved to '{MODEL_PATH}'")