"""
=============================================================
  DISEASE PREDICTION - MODEL TRAINING SCRIPT  (v2)
=============================================================
  Run AFTER expand_dataset.py:
      python train_model.py
=============================================================
"""
import pandas as pd
import numpy as np
import pickle
import os
import zipfile
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

print("="*60)
print("  DISEASE PREDICTION MODEL TRAINER  (v2)")
print("="*60)
print("\n[1/5] Loading dataset...")
TRAINING_PATH = "data/Training.csv"
try:
    df = pd.read_csv(TRAINING_PATH)
    if df.shape[1] < 10:
        raise ValueError("too few columns")
    print("    Loaded as plain CSV.")
except Exception:
    with zipfile.ZipFile(TRAINING_PATH, 'r') as z:
        with z.open('Training.csv') as f:
            df = pd.read_csv(f)
    print("    Loaded from zip format.")
df.columns = [c.strip() for c in df.columns]
print(f"    Shape: {df.shape} | Diseases: {df['prognosis'].nunique()} | Symptoms: {df.shape[1]-1}")

print("\n[2/5] Preparing features...")
feature_columns = list(df.columns[:-1])
X = df[feature_columns].values.astype(np.float32)
y = df['prognosis'].values
le = LabelEncoder()
y_encoded = le.fit_transform(y)
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
print(f"    Features: {len(feature_columns)} | Classes: {len(le.classes_)} | Train: {len(X_train)} | Test: {len(X_test)}")

print("\n[3/5] Training models (takes 3-6 min)...\n")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
models = {
    "Random Forest":     RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42),
    "SVM (RBF)":         SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42),
    "Naive Bayes":       GaussianNB(),
    "Decision Tree":     DecisionTreeClassifier(random_state=42),
}
results = {}
for name, model in models.items():
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    model.fit(X_train, y_train)
    test_acc = accuracy_score(y_test, model.predict(X_test))
    results[name] = {"cv_mean": cv_scores.mean(), "cv_std": cv_scores.std(), "test_acc": test_acc, "model": model}
    print(f"    {name:<22}  CV: {cv_scores.mean()*100:.2f}% +/-{cv_scores.std()*100:.2f}%  |  Test: {test_acc*100:.2f}%")

print("\n    Building Ensemble (RF+GB+SVM soft voting)...")
ensemble = VotingClassifier(estimators=[
    ('rf',  RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)),
    ('gb',  GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42)),
    ('svm', SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42)),
], voting='soft')
cv_scores = cross_val_score(ensemble, X_train, y_train, cv=cv, scoring='accuracy')
ensemble.fit(X_train, y_train)
test_acc = accuracy_score(y_test, ensemble.predict(X_test))
results["Ensemble (RF+GB+SVM)"] = {"cv_mean": cv_scores.mean(), "cv_std": cv_scores.std(), "test_acc": test_acc, "model": ensemble}
print(f"    {'Ensemble (RF+GB+SVM)':<22}  CV: {cv_scores.mean()*100:.2f}% +/-{cv_scores.std()*100:.2f}%  |  Test: {test_acc*100:.2f}%")

best_name = max(results, key=lambda k: results[k]["cv_mean"])
best_model = results[best_name]["model"]
print(f"\n    Best: {best_name} ({results[best_name]['cv_mean']*100:.2f}%)")

print("\n[4/5] Saving artifacts...")
os.makedirs("models", exist_ok=True)
with open("models/best_model.pkl","wb") as f: pickle.dump(best_model, f)
with open("models/label_encoder.pkl","wb") as f: pickle.dump(le, f)
with open("models/feature_columns.pkl","wb") as f: pickle.dump(feature_columns, f)

report = [f"DISEASE PREDICTION MODEL REPORT (v2)\nDataset: {len(df)} rows | {df['prognosis'].nunique()} diseases | {len(feature_columns)} symptoms\n"+"="*55+"\n\n"]
for name, res in results.items():
    star = " <- BEST" if name == best_name else ""
    report.append(f"{name}{star}\n  CV: {res['cv_mean']*100:.2f}% +/- {res['cv_std']*100:.2f}%  |  Test: {res['test_acc']*100:.2f}%\n\n")
y_pred = best_model.predict(X_test)
report.append("\nCLASSIFICATION REPORT\n"+"="*55+"\n")
report.append(classification_report(y_test, y_pred, target_names=le.classes_))
with open("models/model_report.txt","w") as f: f.writelines(report)
print("    Saved: best_model.pkl, label_encoder.pkl, feature_columns.pkl, model_report.txt")

print("\n[5/5] Done!")
print("="*60)
print(f"  Model: {best_name}")
print(f"  Diseases: {len(le.classes_)}  |  Symptoms: {len(feature_columns)}")
print("  Next: python app/predict.py  OR  python app/api.py")
print("="*60)
