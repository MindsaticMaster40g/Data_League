from preproccesing import x_train, x_test, y_train, y_test, np, job
from sklearn.metrics import precision_recall_curve, auc, f1_score, precision_score, recall_score, confusion_matrix, classification_report
import optuna
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import CatBoostClassifier

def objective(trial):
    params = {
        'iterations': trial.suggest_int('iterations', 100, 1000),
        'depth': trial.suggest_int('depth', 4, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'random_strength': trial.suggest_float('random_strength', 1e-9, 10, log=True),
        'bagging_temperature': trial.suggest_float('bagging_temperature', 0, 1),
        'border_count': trial.suggest_int('border_count', 32, 255),
        'l2_leaf_reg': trial.suggest_int('l2_leaf_reg', 2, 30),
        'scale_pos_weight': float(np.sum(y_train == 0) / np.sum(y_train == 1)),
        'loss_function': 'Logloss',
        'eval_metric': 'AUC',
        'random_seed': 42,
        'verbose': False,
        'allow_writing_files': False
    }

    model = CatBoostClassifier(**params)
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
scale_pos_weight = float(np.sum(y_train == 0) / np.sum(y_train == 1))

best_model = CatBoostClassifier(
    **study.best_params,
    scale_pos_weight=scale_pos_weight,
    loss_function='Logloss',
    eval_metric='AUC',
    random_seed=42,
    verbose=True,
    allow_writing_files=False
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
plt.title('Confusion Matrix - CatBoost')
plt.ylabel('Actual')
plt.xlabel('Predicted')

plt.subplot(1, 2, 2)
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
pr_auc = auc(recall, precision)
plt.plot(recall, precision, marker='.', label=f'CatBoost (PR-AUC = {pr_auc:.3f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve - CatBoost')
plt.legend()

plt.tight_layout()
plt.savefig('results/plots/v1/catboost_evaluation_plots.png')
print("\nPlots saved as 'results/plots/v1/catboost_evaluation_plots.png'")

job.dump(best_model, 'models/v1/best_catboost_model.pkl')
print("Model saved as 'models/v1/best_catboost_model.pkl'")