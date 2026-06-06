from preproccesing import x_train, x_test, y_train, y_test, np, job
from sklearn.metrics import precision_recall_curve, auc, f1_score, precision_score, recall_score, confusion_matrix, classification_report
import optuna
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier

def objective(trial):
    n_estimators = trial.suggest_int('n_estimators', 50, 1500) 
    max_depth = trial.suggest_int('max_depth', 3, 35) 
    learning_rate = trial.suggest_float('learning_rate', 0.0001, 0.8, log=True)
    subsample = trial.suggest_float('subsample', 0.2, 1.0)
    colsample_bytree = trial.suggest_float('colsample_bytree', 0.2, 1.0)
    gamma = trial.suggest_float('gamma', 0.0, 5.0) 
    
    scale_pos_weight = float(np.sum(y_train == 0) / np.sum(y_train == 1))

    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        gamma=gamma,
        scale_pos_weight=scale_pos_weight,
        objective='binary:logistic',
        eval_metric='aucpr',
        verbosity=0,
        n_jobs=-1,
        random_state=42
    )

 
    model.fit(x_train, y_train, eval_set=[(x_test, y_test)], verbose=False)
    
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
scale_pos_weight = float(np.sum(y_train == 0) / np.sum(y_train == 1))

best_model = XGBClassifier(
    **study.best_params,
    scale_pos_weight=scale_pos_weight,
    objective='binary:logistic',
    eval_metric='aucpr',
    n_jobs=-1,
    random_state=42,
    verbosity=2
)
best_model.fit(x_train, y_train, eval_set=[(x_test, y_test)], verbose=True)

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
plt.title('Confusion Matrix - XGBoost')
plt.ylabel('Actual')
plt.xlabel('Predicted')

plt.subplot(1, 2, 2)
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
pr_auc = auc(recall, precision)
plt.plot(recall, precision, marker='.', label=f'XGBoost (PR-AUC = {pr_auc:.3f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve - XGBoost')
plt.legend()

plt.tight_layout()
plt.savefig('results/plots/v1/xgb_evaluation_plots.png')
print("\nPlots saved as 'results/plots/v1/xgb_evaluation_plots.png'")

job.dump(best_model, 'models/v1/best_xgb_model.pkl')
print("Model saved as 'models/v1/best_xgb_model.pkl'")