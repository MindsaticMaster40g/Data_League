import sys
import pandas as pd
import numpy as np
import joblib as job
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, auc, f1_score, precision_score, recall_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
sys.path.append('scripts/v3')
from preproccesing_v3 import preprocess_v3

print("--- CATBOOST V3 NATIVE CATEGORICAL TRAINING STARTING ---")
dataset, testset, testset_id, cat_features = preprocess_v3()

X = dataset.drop(columns=['label_noshow'])
y = dataset['label_noshow']
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False, random_state=42)
print("\nLoading V1 model parameters...")
original_model = job.load('models/v1/Catboost.pkl')
params = original_model.get_params()
params['cat_features'] = cat_features
params['random_seed'] = 42
params['verbose'] = 100
params.pop('allow_writing_files', None)

print(f"Parameters to use: {params}")
print("\nTraining CatBoost V3...")
model = CatBoostClassifier(**params)
model.fit(x_train, y_train, eval_set=(x_test, y_test), early_stopping_rounds=50)
job.dump(model, 'models/v3/catboost_v3_native.pkl')

preds_proba = model.predict_proba(x_test)[:, 1]
preds_class = model.predict(x_test)

print("\n--- TEST SET RESULTS (V3) ---")
print(f"F1 Score:  {f1_score(y_test, preds_class):.4f}")
print(f"PR-AUC:    {auc(precision_recall_curve(y_test, preds_proba)[1], precision_recall_curve(y_test, preds_proba)[0]):.4f}")
plt.figure(figsize=(15, 5))
plt.subplot(1, 2, 1)
sns.heatmap(confusion_matrix(y_test, preds_class), annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - CatBoost V3')

plt.subplot(1, 2, 2)
p, r, _ = precision_recall_curve(y_test, preds_proba)
plt.plot(r, p, label=f'AUC={auc(r, p):.4f}')
plt.title('PR Curve - CatBoost V3')
plt.legend()
plt.savefig('results/plots/v3/catboost_v3_plots.png')
print("\nGenerating submission file...")
test_probs = model.predict_proba(testset)[:, 1]
sub = pd.DataFrame({'appointment_id': testset_id, 'label_noshow': test_probs})
sub.to_csv('results/submissions/cat_submission_v3_native.csv', index=False)

print("Done! Model: models/v3, Submission: scripts/submissions")
