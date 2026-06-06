from preproccesing import x_train, x_test, y_train, y_test, np, pd, job
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, auc, f1_score, precision_score, recall_score, confusion_matrix, classification_report
import optuna
import matplotlib.pyplot as plt
import seaborn as sns

print("Starting Random Forest optimization with Optuna...")

def objective(trial):
    n_estimators = trial.suggest_int('n_estimators', 50, 1000) # Reduced from 1500 to 1000
    max_depth = trial.suggest_int('max_depth', 5, 30)          # Reduced from 50 to 30
    min_samples_split = trial.suggest_int('min_samples_split', 2, 30) # Reduced from 50 to 30
    min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 15)   # Reduced from 20 to 15
    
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

print("\nBest Tuning Results (PR-AUC):")
print(f"Best PR-AUC Value: {study.best_value}")
print(f"Best Parameters: {study.best_params}")

print("\n--- TUNING DONE, TRAINING BEST MODEL ---")
best_model = RandomForestClassifier(
    **study.best_params,
    class_weight='balanced',
    n_jobs=-1,
    random_state=42,
    verbose=2
)
best_model.fit(x_train, y_train)

y_pred_proba = best_model.predict_proba(x_test)[:, 1]
y_pred = best_model.predict(x_test)

print("\n--- TEST SET RESULTS ---")
print(f"F1 Score:  {f1_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')

plt.subplot(1, 2, 2)
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
pr_auc = auc(recall, precision)
plt.plot(recall, precision, marker='.', label=f'Random Forest (PR-AUC = {pr_auc:.3f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend()

plt.tight_layout()
plt.savefig('results/plots/v1/rf_evaluation_plots.png')
print("\nPlots saved as 'results/plots/v1/rf_evaluation_plots.png'")

job.dump(best_model, 'models/v1/best_rf_model.pkl')
print("Model saved as 'models/v1/best_rf_model.pkl'")
