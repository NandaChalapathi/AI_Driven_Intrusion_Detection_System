import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import xgboost as xgb

# 1. Load the dataset
print("Loading dataset...")
df = pd.read_csv("UNSW_NB15_Dataset.csv")

# 2. Separate features (X) and binary target (y)
# Drop 'attack_cat' to prevent data leakage when predicting 'label' (0 = Normal, 1 = Attack)
X = df.drop(columns=["attack_cat", "label"])
y = df["label"]

# 3. Encode categorical columns ('proto', 'service', 'state')
for col in ["proto", "service", "state"]:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))

# 4. Split into 80% training and 20% testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Train the Binary XGBoost Classifier
print("Training binary XGBoost model...")
model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=50
)

# 6. Evaluate the model
print("\n--- Binary Evaluation Results ---")
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print(classification_report(y_test, y_pred, target_names=["Normal", "Attack"]))
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 7. Save the trained model
model.save_model("xgboost_unsw_nb15.json")
print("\nModel saved to xgboost_unsw_nb15.json")