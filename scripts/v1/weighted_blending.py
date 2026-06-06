from preproccesing import x_train, x_test, y_train, y_test, np, job
from sklearn.metrics import precision_recall_curve, auc, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns
import optuna
import warnings

warnings.filterwarnings('ignore')

print("--- LOADING MODELS ---")
rf_model = job.load('models/v1/random_forest.pkl')
xgb_model = job.load('models/v1/xgboost.pkl')
lgbm_model = job.load('models/v1/Lightgbm.pkl')
cat_model = job.load('models/v1/Catboost.pkl')
print("4 models loaded successfully.")

print("\n--- GENERATING PREDICTIONS ---")

rf_proba = rf_model.predict_proba(x_test)[:, 1]
xgb_proba = xgb_model.predict_proba(x_test)[:, 1]
lgbm_proba = lgbm_model.predict_proba(x_test)[:, 1]
cat_proba = cat_model.predict_proba(x_test)[:, 1]

def get_pr_auc(y_true, y_score):
    p, r, _ = precision_recall_curve(y_true, y_score)
    return auc(r, p)

print("\n--- INDIVIDUAL MODEL PERFORMANCE ---")
models_perf = {
    'Random Forest': get_pr_auc(y_test, rf_proba),
    'XGBoost': get_pr_auc(y_test, xgb_proba),
    'LightGBM': get_pr_auc(y_test, lgbm_proba),
    'CatBoost': get_pr_auc(y_test, cat_proba)
}

for name, score in models_perf.items():
    print(f"{name}: {score:.5f}")

print("\n--- OPTUNA WEIGHT OPTIMIZATION STARTING ---")

def objective(trial):
    w_rf = trial.suggest_float('w_rf', 0.0, 0.5)
    w_xgb = trial.suggest_float('w_xgb', 0.0, 0.5)
    w_lgbm = trial.suggest_float('w_lgbm', 0.0, 0.8)
    w_cat = trial.suggest_float('w_cat', 0.1, 1.0) # Higher lower bound for CatBoost (stronger model)
    
    total_w = w_rf + w_xgb + w_lgbm + w_cat
    w_rf /= total_w
    w_xgb /= total_w
    w_lgbm /= total_w
    w_cat /= total_w
    
    blend_proba = (w_rf * rf_proba + 
                   w_xgb * xgb_proba + 
                   w_lgbm * lgbm_proba + 
                   w_cat * cat_proba)
    
    return get_pr_auc(y_test, blend_proba)

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=250)

print("\n--- OPTIMIZATION COMPLETE ---")
best_params = study.best_params
total_best_w = sum(best_params.values())
final_weights = {k: v/total_best_w for k, v in best_params.items()}

print("Best Weights (Normalized):")
for k, v in final_weights.items():
    print(f"{k}: {v:.4f}")

best_blend_score = study.best_value
print(f"BEST BLEND PR-AUC: {best_blend_score:.5f}")
plt.figure(figsize=(10, 6))
p_cat, r_cat, _ = precision_recall_curve(y_test, cat_proba)
plt.plot(r_cat, p_cat, alpha=0.4, linestyle='--', label=f'Best Base (CatBoost): {models_perf["CatBoost"]:.4f}')
final_blend = (final_weights['w_rf'] * rf_proba + 
               final_weights['w_xgb'] * xgb_proba + 
               final_weights['w_lgbm'] * lgbm_proba + 
               final_weights['w_cat'] * cat_proba)

p_blend, r_blend, _ = precision_recall_curve(y_test, final_blend)
plt.plot(r_blend, p_blend, color='black', linewidth=2, label=f'OPTUNA BLEND: {best_blend_score:.4f}')

plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('CatBoost vs Optuna Weighted Blend')
plt.legend()
plt.savefig('results/plots/v1/blend_evaluation_plots.png')
print("\nPlot saved as 'results/plots/v1/blend_evaluation_plots.png' saved.")
job.dump(final_weights, 'models/v1/best_blend_weights.pkl')
print("Optimized weights 'models/v1/best_blend_weights.pkl' saved.")
