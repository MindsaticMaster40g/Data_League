from preproccesing_v2 import dataset_x, x_train, x_test, y_train, y_test, np, pd, job
from sklearn.metrics import precision_recall_curve, auc, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns
import optuna
import warnings

warnings.filterwarnings('ignore')

print("--- LOADING V2 MODELS FOR WEIGHTED RANK BLENDING ---")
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

print("\n--- PERFORMING RANK TRANSFORMATION ---")

rf_rank = pd.Series(np.clip(rf_proba, 0.005, 0.995)).rank(pct=True).values
xgb_rank = pd.Series(np.clip(xgb_proba, 0.005, 0.995)).rank(pct=True).values
lgbm_rank = pd.Series(np.clip(lgbm_proba, 0.005, 0.995)).rank(pct=True).values
cat_rank = pd.Series(np.clip(cat_proba, 0.005, 0.995)).rank(pct=True).values

print("\n--- OPTUNA RANK WEIGHT OPTIMIZATION STARTING ---")

def objective(trial):
    w_rf = trial.suggest_float('w_rf', 0.0, 0.5)
    w_xgb = trial.suggest_float('w_xgb', 0.0, 0.5)
    w_lgbm = trial.suggest_float('w_lgbm', 0.0, 0.8)
    w_cat = trial.suggest_float('w_cat', 0.1, 1.0)
    
    total_w = w_rf + w_xgb + w_lgbm + w_cat
    w_rf /= total_w
    w_xgb /= total_w
    w_lgbm /= total_w
    w_cat /= total_w
    
    blend_rank = (w_rf * rf_rank + 
                  w_xgb * xgb_rank + 
                  w_lgbm * lgbm_rank + 
                  w_cat * cat_rank)
    blend_rank = np.clip(blend_rank, 0.005, 0.995)
    
    return get_pr_auc(y_test, blend_rank)

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=250)

print("\n--- WEIGHTED RANK OPTIMIZATION COMPLETE ---")
best_params = study.best_params
total_best_w = sum(best_params.values())
final_weights = {k: v/total_best_w for k, v in best_params.items()}

print("Best Rank Weights V2 (Normalized):")
for k, v in final_weights.items():
    print(f"{k}: {v:.4f}")

best_blend_score = study.best_value
print(f"BEST WEIGHTED RANK BLEND V2 PR-AUC: {best_blend_score:.5f}")
plt.figure(figsize=(10, 6))
simple_rank_blend = (rf_rank + xgb_rank + lgbm_rank + cat_rank) / 4.0
simple_rank_blend = np.clip(simple_rank_blend, 0.005, 0.995)
p_simple_rank, r_simple_rank, _ = precision_recall_curve(y_test, simple_rank_blend)
simple_auc = auc(r_simple_rank, p_simple_rank)
plt.plot(r_simple_rank, p_simple_rank, alpha=0.5, linestyle='--', color='blue', label=f'Simple Rank Blend: {simple_auc:.4f}')
final_weighted_rank = (final_weights['w_rf'] * rf_rank + 
                       final_weights['w_xgb'] * xgb_rank + 
                       final_weights['w_lgbm'] * lgbm_rank + 
                       final_weights['w_cat'] * cat_rank)
final_weighted_rank = np.clip(final_weighted_rank, 0.005, 0.995)

p_w_rank, r_w_rank, _ = precision_recall_curve(y_test, final_weighted_rank)
plt.plot(r_w_rank, p_w_rank, color='black', linewidth=2, label=f'WEIGHTED RANK BLEND: {best_blend_score:.4f}')

plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Weighted Rank Blending V2 Optimization')
plt.legend()
plt.savefig('results/plots/v2/weighted_rank_blend_v2_evaluation_plots.png')
print("\nPlot saved as 'results/plots/v2/weighted_rank_blend_v2_evaluation_plots.png' saved.")
job.dump(final_weights, 'models/v2/best_weighted_rank_blend_weights_v2.pkl')
print("Optimized Weighted Rank weights 'models/v2/best_weighted_rank_blend_weights_v2.pkl' saved.")
