from preproccesing_v2 import x_train, x_test, y_train, y_test, np, pd, job
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import precision_recall_curve, auc, f1_score, precision_score, recall_score, confusion_matrix, classification_report
import optuna
import matplotlib.pyplot as plt
import seaborn as sns

print("Starting Random Forest V2 optimization with Optuna + Patient History + Time Features + Target Encoding...")

def objective(trial):
    n_estimators = trial.suggest_int('n_estimators', 50, 930)
    max_depth = trial.suggest_int('max_depth', 5, 30)         
    min_samples_split = trial.suggest_int('min_samples_split', 2, 30) 
    min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 15)   
    
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        class_weight='balanced',
        n_jobs=-1,
        random_state=42,
        verbose=0
    )
    
    model.fit(x_train, y_train)
    
    y_pred_proba = model.predict_proba(x_test)[:, 1]
    
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = auc(recall, precision)
    
    return pr_auc

optuna.logging.set_verbosity(optuna.logging.INFO)
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=55)

print("\nBest Tuning Results V2 (PR-AUC):")
print(f"Best PR-AUC Value: {study.best_value}")
print(f"Best Parameters: {study.best_params}")

print("\n--- TUNING DONE, TRAINING BEST MODEL V2 WITH CALIBRATION ---")
best_model = RandomForestClassifier(
    **study.best_params,
    class_weight='balanced',
    n_jobs=-1,
    random_state=42,
    verbose=0
)
calibrated_model = CalibratedClassifierCV(best_model, method='isotonic', cv=10)
calibrated_model.fit(x_train, y_train)

y_pred_proba = calibrated_model.predict_proba(x_test)[:, 1]
y_pred_proba = np.clip(y_pred_proba, 0.005, 0.995)
y_pred = calibrated_model.predict(x_test)

print("\n--- TEST SET RESULTS V2 ---")
print(f"F1 Score:  {f1_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")

plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens')
plt.title('Confusion Matrix - RF V2')
plt.ylabel('Actual')
plt.xlabel('Predicted')

plt.subplot(1, 2, 2)
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
pr_auc = auc(recall, precision)
plt.plot(recall, precision, marker='.', color='green', label=f'RF V2 (PR-AUC = {pr_auc:.3f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('PR Curve - RF V2')
plt.legend()

plt.tight_layout()
plt.savefig('results/plots/v2/rf_v2_evaluation_plots.png')
print("\nPlots saved as 'results/plots/v2/rf_v2_evaluation_plots.png'")

job.dump(calibrated_model, 'models/v2/random_forest_v2.pkl')
print("Calibrated model saved as 'models/v2/random_forest_v2.pkl'")
