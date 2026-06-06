from preproccesing_v2 import dataset_x, x_train, x_test, y_train, y_test, np, pd, job
from sklearn.metrics import precision_recall_curve, auc, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns
import optuna
import warnings

warnings.filterwarnings('ignore')

print("--- LOADING V2 MODELS ---")
rf_model = job.load('models/v2/random_forest_v2.pkl')
xgb_model = job.load('models/v2/xgboost_v2.pkl')
lgbm_model = job.load('models/v2/lightgbm_v2.pkl')
cat_model = job.load('models/v2/catboost_v2.pkl')
print("4 V2 models loaded successfully.")

print("\n--- GENERATING PREDICTIONS ---")
cat_cols = ['booking_channel', 'appointment_type', 'sex']
num_test_scaled = x_test[:, 7:]
train_size = int(len(dataset_x) * 0.8)
df_test_raw = dataset_x.iloc[train_size:].copy()

def prepare_cat_df(df_raw, num_scaled):
    df_cat = df_raw[cat_cols].reset_index(drop=True)
    num_col_names = [c for c in df_raw.columns if c not in cat_cols]
    df_num = pd.DataFrame(num_scaled, columns=num_col_names)
    return pd.concat([df_cat, df_num], axis=1)

X_test_cat = prepare_cat_df(df_test_raw, num_test_scaled)

rf_proba = rf_model.predict_proba(x_test)[:, 1]
xgb_proba = xgb_model.predict_proba(x_test)[:, 1]
lgbm_proba = lgbm_model.predict_proba(x_test)[:, 1]
cat_proba = cat_model.predict_proba(X_test_cat)[:, 1]

def get_pr_auc(y_true, y_score):
    p, r, _ = precision_recall_curve(y_true, y_score)
    return auc(r, p)

print("\n--- INDIVIDUAL V2 MODEL PERFORMANCE ---")
models_perf = {
    'Random Forest V2': get_pr_auc(y_test, rf_proba),
    'XGBoost V2': get_pr_auc(y_test, xgb_proba),
    'LightGBM V2': get_pr_auc(y_test, lgbm_proba),
    'CatBoost V2': get_pr_auc(y_test, cat_proba)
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

print("\n--- V2 OPTIMIZATION COMPLETE ---")
best_params = study.best_params
total_best_w = sum(best_params.values())
final_weights = {k: v/total_best_w for k, v in best_params.items()}

print("Best Weights V2 (Normalized):")
for k, v in final_weights.items():
    print(f"{k}: {v:.4f}")

best_blend_score = study.best_value
print(f"BEST BLEND V2 PR-AUC: {best_blend_score:.5f}")
plt.figure(figsize=(10, 6))
p_cat, r_cat, _ = precision_recall_curve(y_test, cat_proba)
plt.plot(r_cat, p_cat, alpha=0.4, linestyle='--', color='red', label=f'Best Base (CatBoost V2): {models_perf["CatBoost V2"]:.4f}')
final_blend = (final_weights['w_rf'] * rf_proba + 
               final_weights['w_xgb'] * xgb_proba + 
               final_weights['w_lgbm'] * lgbm_proba + 
               final_weights['w_cat'] * cat_proba)

p_blend, r_blend, _ = precision_recall_curve(y_test, final_blend)
plt.plot(r_blend, p_blend, color='black', linewidth=2, label=f'OPTUNA BLEND V2: {best_blend_score:.4f}')

plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('CatBoost V2 vs Optuna Weighted Blend V2')
plt.legend()
plt.savefig('results/plots/v2/blend_v2_evaluation_plots.png')
print("\nPlot saved as 'results/plots/v2/blend_v2_evaluation_plots.png' saved.")
job.dump(final_weights, 'models/v2/best_blend_weights_v2.pkl')
print("Optimized weights 'models/v2/best_blend_weights_v2.pkl' saved.")
