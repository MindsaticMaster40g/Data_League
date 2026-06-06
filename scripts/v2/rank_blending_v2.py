from preproccesing_v2 import dataset_x, x_train, x_test, y_train, y_test, np, pd, job
from sklearn.metrics import precision_recall_curve, auc, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

print("--- LOADING V2 MODELS FOR RANK BLENDING ---")
rf_model = job.load('models/v2/random_forest_v2.pkl')
xgb_model = job.load('models/v2/xgboost_v2.pkl')
lgbm_model = job.load('models/v2/lightgbm_v2_01.pkl')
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

print("\n--- COMPUTING RANK BLENDING ---")

rf_rank = pd.Series(np.clip(rf_proba, 0.005, 0.995)).rank(pct=True)
xgb_rank = pd.Series(np.clip(xgb_proba, 0.005, 0.995)).rank(pct=True)
lgbm_rank = pd.Series(np.clip(lgbm_proba, 0.005, 0.995)).rank(pct=True)
cat_rank = pd.Series(np.clip(cat_proba, 0.005, 0.995)).rank(pct=True)
rank_blend_score = (rf_rank + xgb_rank + lgbm_rank + cat_rank) / 4.0
rank_blend_score = np.clip(rank_blend_score, 0.005, 0.995)

final_score = get_pr_auc(y_test, rank_blend_score)
print(f"RANK BLENDING V2 PR-AUC: {final_score:.5f}")
plt.figure(figsize=(10, 6))
p_cat, r_cat, _ = precision_recall_curve(y_test, cat_proba)
plt.plot(r_cat, p_cat, alpha=0.4, linestyle='--', color='red', label=f'Best Base (CatBoost V2): {models_perf["CatBoost V2"]:.4f}')

p_rank, r_rank, _ = precision_recall_curve(y_test, rank_blend_score)
plt.plot(r_rank, p_rank, color='blue', linewidth=2, label=f'RANK BLEND V2: {final_score:.4f}')

plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('CatBoost V2 vs Rank Blending V2')
plt.legend()
plt.savefig('results/plots/v2/rank_blend_v2_evaluation_plots.png')
print("\nPlot saved as 'results/plots/v2/rank_blend_v2_evaluation_plots.png' saved.")

print("\nRank Blending complete!")
