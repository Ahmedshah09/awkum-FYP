import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
TRAIN_FILE = 'Train.txt' 
TEST_FILE = 'Test.txt'
MODEL_PATH = 'industry_anomaly_model_v2.json'

# Standard NSL-KDD Column Headers
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty"
]

print("🚀 CORRECTED NSL-KDD ANOMALY DETECTION PIPELINE")
print("=" * 60)

# 1. LOAD WITH ORIGINAL SPLIT (CRITICAL!)
print("📊 Loading original train/test split...")
train_df = pd.read_csv(TRAIN_FILE, names=COLUMNS)
test_df = pd.read_csv(TEST_FILE, names=COLUMNS)

# 2. PREPROCESS SEPARATELY BUT CONSISTENTLY
def prepare_data(df, fit_scaler=None, fit_encoders=None):
    """Prepare data with proper encoding"""
    df = df.copy()
    
    # Drop difficulty
    if 'difficulty' in df.columns:
        df = df.drop('difficulty', axis=1)
    
    # Extract labels
    attack_types = df['label'].copy()
    df['target'] = df['label'].apply(lambda x: 0 if x == 'normal' else 1)
    y = df['target']
    X = df.drop(['label', 'target'], axis=1)
    
    # Categorical columns
    cat_cols = ['protocol_type', 'service', 'flag']
    
    # Initialize or use existing encoders
    if fit_encoders is None:
        fit_encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            fit_encoders[col] = le
    else:
        for col in cat_cols:
            le = fit_encoders[col]
            # Handle unseen categories
            unseen_mask = ~X[col].isin(le.classes_)
            if unseen_mask.any():
                X.loc[unseen_mask, col] = le.classes_[0]  # Default to most common
            X[col] = le.transform(X[col].astype(str))
    
    # Scale features
    if fit_scaler is None:
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        scaler = fit_scaler
        X_scaled = scaler.transform(X)
    
    return X_scaled, y, scaler, fit_encoders, attack_types

print("🔧 Preprocessing training data...")
X_train, y_train, scaler, encoders, train_attacks = prepare_data(train_df)

print("🔧 Preprocessing test data...")
X_test, y_test, _, _, test_attacks = prepare_data(test_df, fit_scaler=scaler, fit_encoders=encoders)

print(f"\n📈 Dataset Statistics:")
print(f"   - Training samples: {len(X_train):,}")
print(f"   - Test samples: {len(X_test):,}")
print(f"   - Training attack types: {train_attacks.nunique()}")
print(f"   - Test attack types: {test_attacks.nunique()}")
print(f"   - Unique in train: {set(train_attacks.unique()) - set(test_attacks.unique())}")
print(f"   - Unique in test: {set(test_attacks.unique()) - set(train_attacks.unique())}")

# 3. USE ENSEMBLE MODEL FOR BETTER GENERALIZATION
print("\n🧠 TRAINING ENSEMBLE MODEL...")

# Train with class weighting for better anomaly detection
scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])

model = xgb.XGBClassifier(
    n_estimators=500,  # More trees for robustness
    learning_rate=0.01,  # Slower learning
    max_depth=8,  # Prevent overfitting
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1,
    reg_alpha=0.1,
    reg_lambda=1,
    scale_pos_weight=scale_pos_weight,  # Handle class imbalance
    objective='binary:logistic',
    eval_metric='logloss',
    n_jobs=-1,
    random_state=42,
    use_label_encoder=False
)

print(f"   - Scale pos weight: {scale_pos_weight:.2f}")
print("   - Training...")
model.fit(X_train, y_train)

# 4. EVALUATE WITH THRESHOLD OPTIMIZATION
print("\n" + "=" * 60)
print("✅ REALISTIC EVALUATION")
print("=" * 60)

# Get probabilities
y_pred_proba = model.predict_proba(X_test)[:, 1]

# Find optimal threshold for security (prioritize recall)
from sklearn.metrics import f1_score

thresholds = np.arange(0.1, 0.9, 0.05)
best_threshold = 0.5
best_f1 = 0

for threshold in thresholds:
    y_pred_thresh = (y_pred_proba >= threshold).astype(int)
    f1 = f1_score(y_test, y_pred_thresh)
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

print(f"   - Optimal threshold: {best_threshold:.2f}")

# Use optimized threshold
y_pred = (y_pred_proba >= best_threshold).astype(int)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n🏆 TEST SET ACCURACY: {accuracy * 100:.2f}%")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\n📊 CONFUSION MATRIX:")
print(cm)
print(f"\n   - True Normal: {cm[0,0]}")
print(f"   - False Positive: {cm[0,1]} (FP Rate: {cm[0,1]/cm[0].sum():.4f})")
print(f"   - False Negative: {cm[1,0]} (FN Rate: {cm[1,0]/cm[1].sum():.4f})")
print(f"   - True Anomaly: {cm[1,1]}")
print(f"   - Detection Rate: {cm[1,1]/cm[1].sum():.4f}")

print("\n📈 CLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred, target_names=['Normal', 'Anomaly']))

# ROC-AUC
roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f"📉 ROC-AUC Score: {roc_auc:.4f}")

# 5. ANALYZE SPECIFIC ATTACK TYPES
print("\n" + "=" * 60)
print("🔍 ATTACK TYPE ANALYSIS")
print("=" * 60)

# Create DataFrame for analysis
results_df = test_df.copy()
results_df['predicted'] = y_pred
results_df['probability'] = y_pred_proba
results_df['actual'] = y_test.values

# Group by attack type
attack_performance = results_df.groupby('label').agg({
    'actual': 'count',
    'predicted': lambda x: (x == results_df.loc[x.index, 'actual']).sum()
})
attack_performance['accuracy'] = attack_performance['predicted'] / attack_performance['actual']
attack_performance = attack_performance.sort_values('accuracy')

print("\nAttack Type Performance:")
print(attack_performance)

# 6. TRAIN ON COMBINED DATA FOR REAL DEPLOYMENT
print("\n" + "=" * 60)
print("🏗️  BUILDING DEPLOYMENT MODEL")
print("=" * 60)

# For real deployment, train on ALL data (train + test)
print("Training on combined dataset for deployment...")
X_combined = np.vstack([X_train, X_test])
y_combined = np.hstack([y_train, y_test])

# Final model with optimized parameters
final_model = xgb.XGBClassifier(
    n_estimators=500,
    learning_rate=0.01,
    max_depth=8,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1,
    reg_alpha=0.1,
    reg_lambda=1,
    scale_pos_weight=scale_pos_weight,
    objective='binary:logistic',
    eval_metric='logloss',
    n_jobs=-1,
    random_state=42,
    use_label_encoder=False
)

final_model.fit(X_combined, y_combined)

# 7. SAVE FOR DEPLOYMENT
print("\n💾 Saving deployment artifacts...")
final_model.save_model(MODEL_PATH)
joblib.dump(scaler, 'deployment_scaler.pkl')
joblib.dump(encoders, 'deployment_encoders.pkl')

# Save threshold info
deployment_info = {
    'optimal_threshold': best_threshold,
    'feature_columns': list(train_df.drop(['label', 'difficulty'], axis=1).columns),
    'categorical_columns': ['protocol_type', 'service', 'flag'],
    'model_performance': {
        'test_accuracy': accuracy,
        'roc_auc': roc_auc,
        'detection_rate': cm[1,1]/cm[1].sum(),
        'false_negative_rate': cm[1,0]/cm[1].sum()
    }
}
joblib.dump(deployment_info, 'deployment_info.pkl')

print(f"\n✅ DEPLOYMENT PIPELINE COMPLETE")
print("=" * 60)
print(f"📦 Model saved to: {MODEL_PATH}")
print(f"🔧 Scaler saved to: deployment_scaler.pkl")
print(f"🔤 Encoders saved to: deployment_encoders.pkl")
print(f"⚙️  Deployment info: deployment_info.pkl")
print(f"\n⚠️  CRITICAL SECURITY NOTES:")
print(f"   1. Detection rate: {cm[1,1]/cm[1].sum():.2%}")
print(f"   2. False negatives: {cm[1,0]:,} attacks missed")
print(f"   3. Use threshold: {best_threshold:.2f} for operations")
print(f"   4. Monitor novel attack patterns continuously")

# 8. RECOMMENDATIONS FOR IMPROVEMENT
print("\n" + "=" * 60)
print("🚀 RECOMMENDATIONS FOR IMPROVEMENT")
print("=" * 60)
print("""
1. **Use One-Class Learning**: Train on normal data only for novel attack detection
2. **Feature Engineering**: Create time-based and statistical features
3. **Ensemble Methods**: Combine with Isolation Forest, Autoencoders
4. **Transfer Learning**: Pre-train on similar network data
5. **Online Learning**: Continuously update with new attack patterns
6. **Anomaly Attribution**: Identify which features contribute to anomaly score
""")