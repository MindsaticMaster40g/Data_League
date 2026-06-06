import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import joblib as job
from catboost import CatBoostClassifier
from sklearn.metrics import precision_recall_curve, auc, f1_score, precision_score, recall_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

print("--- CATBOOST V2.5 NATIVE CATEGORICAL STARTING ---")
dataset = pd.read_csv('data/appointments_train.csv')
testset = pd.read_csv('data/appointments_test.csv')
patients = pd.read_csv('data/patients.csv')
clinics = pd.read_csv('data/clinics.csv')

dataset = dataset.merge(patients, on='patient_id', how='left')
dataset = dataset.merge(clinics, on='clinic_id', how='left', suffixes=('', '_clinic'))
testset = testset.merge(patients, on='patient_id', how='left')
testset = testset.merge(clinics, on='clinic_id', how='left', suffixes=('', '_clinic'))

dataset.drop(columns=['appointment_id', 'patient_id', 'clinic_id'], inplace=True)
testset_id = testset['appointment_id']

testset.drop(columns=['appointment_id', 'patient_id', 'clinic_id'], inplace=True, errors='ignore')
dataset.loc[dataset['sms_sent'] == 0, 'sms_lead_hours'] = dataset.loc[dataset['sms_sent'] == 0, 'sms_lead_hours'].fillna(-1)
testset.loc[testset['sms_sent'] == 0, 'sms_lead_hours'] = testset.loc[testset['sms_sent'] == 0, 'sms_lead_hours'].fillna(-1)

median_sms_lead = dataset.loc[dataset['sms_sent'] == 1, 'sms_lead_hours'].median()
dataset.loc[dataset['sms_sent'] == 1, 'sms_lead_hours'] = dataset.loc[dataset['sms_sent'] == 1, 'sms_lead_hours'].fillna(median_sms_lead)
testset.loc[testset['sms_sent'] == 1, 'sms_lead_hours'] = testset.loc[testset['sms_sent'] == 1, 'sms_lead_hours'].fillna(median_sms_lead)
dataset['appointment_datetime'] = pd.to_datetime(dataset['appointment_datetime']).astype('int64') // 10**9
dataset['booking_datetime'] = pd.to_datetime(dataset['booking_datetime']).astype('int64') // 10**9
testset['appointment_datetime'] = pd.to_datetime(testset['appointment_datetime']).astype('int64') // 10**9
testset['booking_datetime'] = pd.to_datetime(testset['booking_datetime']).astype('int64') // 10**9

dataset = dataset.sort_values('appointment_datetime').reset_index(drop=True)

dataset_x = dataset.drop(columns=['label_noshow', 'specialty_clinic'])
y = dataset['label_noshow']
testset_x = testset.drop(columns=['specialty_clinic'])

categorical_columns = ['specialty', 'booking_channel', 'appointment_type', 'sex']
dataset_x[categorical_columns] = dataset_x[categorical_columns].fillna('Missing')
testset_x[categorical_columns] = testset_x[categorical_columns].fillna('Missing')

x_train, x_test, y_train, y_test = train_test_split(dataset_x, y, test_size=0.2, shuffle=False, random_state=42)

print("\nLoading V1 model parameters...")
original_model = job.load('models/v1/Catboost.pkl')
best_params = original_model.get_params()
best_params['random_seed'] = 42
best_params['cat_features'] = categorical_columns

print(f"Optimal Parameters: {best_params}")

print("\nModel Training Starting (No Optuna, Native Categorical ON)...")
model = CatBoostClassifier(**best_params)
model.fit(x_train, y_train, eval_set=(x_test, y_test), early_stopping_rounds=50, verbose=100)

print("\nSaving trained model...")
job.dump(model, 'models/v2.5/catboost_native.pkl')

preds_proba = model.predict_proba(x_test)[:, 1]
preds_class = model.predict(x_test)

print("\n--- TEST SET RESULTS ---")
print(f"F1 Score:  {f1_score(y_test, preds_class):.4f}")
print(f"Precision: {precision_score(y_test, preds_class):.4f}")
print(f"Recall:    {recall_score(y_test, preds_class):.4f}")
print("\nClassification Report:\n", classification_report(y_test, preds_class))
plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
cm = confusion_matrix(y_test, preds_class)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - CatBoost V2.5 Native')
plt.ylabel('Actual')
plt.xlabel('Predicted')

plt.subplot(1, 2, 2)
precision, recall, _ = precision_recall_curve(y_test, preds_proba)
pr_auc = auc(recall, precision)
plt.plot(recall, precision, marker='.', label=f'CatBoost Native (PR-AUC = {pr_auc:.3f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve - CatBoost V2.5 Native')
plt.legend()

plt.tight_layout()
plt.savefig('results/plots/v2.5/catboost_native_evaluation_plots.png')
print("Plots saved as 'results/plots/v2.5/catboost_native_evaluation_plots.png'")

print("\nGenerating test set predictions...")
preds_test = model.predict_proba(testset_x)[:, 1]
sub = pd.DataFrame({'appointment_id': testset_id, 'label_noshow': preds_test})
sub.to_csv('results/submissions/cat_submission_2.5_native.csv', index=False)

print("Done! Native Categorical V2.5 file created.")
