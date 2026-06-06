from preproccesing_v2 import x_train, x_test, y_train, y_test, np, job
from sklearn.metrics import precision_recall_curve, auc, f1_score, precision_score, recall_score, confusion_matrix, classification_report
from sklearn.calibration import CalibratedClassifierCV
import optuna
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb
import warnings

warnings.filterwarnings('ignore')

print("Starting LightGBM V2 optimization with Optuna + Patient History + Time Features + Target Encoding...")

def objective(trial):
    n_estimators = trial.suggest_int('n_estimators', 50, 1000)
    max_depth = trial.suggest_int('max_depth', 3, 20)
    max_leaves = min(2**max_depth, 150)
    num_leaves = trial.suggest_int('num_leaves', 2, max_leaves)
    learning_rate = trial.suggest_float('learning_rate', 0.001, 0.5, log=True)
    subsample = trial.suggest_float('subsample', 0.4, 1.0)
    colsample_bytree = trial.suggest_float('colsample_bytree', 0.4, 1.0)
    
    scale_pos_weight = float(np.sum(y_train == 0) / np.sum(y_train == 1))

    model = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        scale_pos_weight=scale_pos_weight,
        objective='binary',
        n_jobs=-1,
        random_state=42,
        verbose=-1
    )

    model.fit(x_train, y_train)
    
    y_pred_proba = model.predict_proba(x_test)[:, 1]
    
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = auc(recall, precision)
    
    return pr_auc

optuna.logging.set_verbosity(optuna.logging.INFO)
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=60)

print("\nBest Tuning Results V2 (PR-AUC):")
print(f"Best PR-AUC Value: {study.best_value}")
print(f"Best Parameters: {study.best_params}")

print("\n--- TUNING DONE, TRAINING BEST MODEL V2 ---")
scale_pos_weight = float(np.sum(y_train == 0) / np.sum(y_train == 1))

best_model = lgb.LGBMClassifier(
    **study.best_params,
    scale_pos_weight=scale_pos_weight,
    objective='binary',
    n_jobs=-1,
    random_state=42,
    verbose=-1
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
sns.heatmap(cm, annot=True, fmt='d', cmap='Purples')
plt.ylabel('Actual')
plt.xlabel('Predicted')

plt.subplot(1, 2, 2)
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
pr_auc = auc(recall, precision)
plt.plot(recall, precision, marker='.', color='purple', label=f'LightGBM V2 (PR-AUC = {pr_auc:.3f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('PR Curve - LGBM V2')
plt.legend()

plt.tight_layout()
plt.savefig('results/plots/v2/lgbm_v2_evaluation_plots.png')
print("\nPlots saved as 'results/plots/v2/lgbm_v2_evaluation_plots.png'")

job.dump(calibrated_model, 'models/v2/lightgbm_v2.pkl')
print("Calibrated model saved as 'models/v2/lightgbm_v2.pkl'")
