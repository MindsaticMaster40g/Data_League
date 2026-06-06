import pandas as pd
import numpy as np
import joblib as job
from sklearn.metrics import precision_recall_curve, auc
import warnings

warnings.filterwarnings('ignore')

print("--- LOADING DATA AND MODELS ---")
import sys
sys.path.append("scripts/v2")
from preproccesing_v2 import testset_x, ct, testset_id
scaler = job.load('models/v2/scaler_v2.pkl')

print("Data loaded. Transforming test set...")
X_all_test = ct.transform(testset_x)
X_all_test_scaled = scaler.transform(X_all_test)

print(f"Test set shape: {X_all_test_scaled.shape}")

# --- SUBMISSION 1: CATBOOST ---
# print("\n--- SUBMISSION 1 (CATBOOST) GENERATING ---")
# cat_proba = catboost_model.predict_proba(X_all_test_scaled)[:, 1]
# sub1 = pd.DataFrame({'appointment_id': testset_id, 'label_noshow': cat_proba})
# sub1.to_csv('results/submissions/submission_1.csv', index=False)
# print("submission_1.csv saved.")

# --- SUBMISSION 2: STACKING ---
# print("\n--- SUBMISSION 2 (STACKING) GENERATING ---")
# try:
#     stack_proba = stack_model.predict_proba(X_all_test_scaled)[:, 1]
# except AttributeError:
#     decision_scores = stack_model.decision_function(X_all_test_scaled)
#     stack_proba = 1 / (1 + np.exp(-decision_scores))
# sub2 = pd.DataFrame({'appointment_id': testset_id, 'label_noshow': stack_proba})
# sub2.to_csv('results/submissions/submission_2.csv', index=False)
# print("submission_2.csv saved.")

# --- SUBMISSION 3: WEIGHTED BLEND (OPTUNA) ---
# print("\n--- SUBMISSION 3 (WEIGHTED BLEND) GENERATING ---")
# rf_model = job.load('models/v2/random_forest.pkl')
# xgb_model = job.load('models/v2/xgboost.pkl')
# lgbm_model = job.load('models/v2/Lightgbm.pkl')
# catboost_model = job.load('models/v2/Catboost.pkl')
# best_weights = job.load('models/v2/best_blend_weights.pkl')
# rf_t = rf_model.predict_proba(X_all_test_scaled)[:, 1]
# xgb_t = xgb_model.predict_proba(X_all_test_scaled)[:, 1]
# lgbm_t = lgbm_model.predict_proba(X_all_test_scaled)[:, 1]
# cat_t = catboost_model.predict_proba(X_all_test_scaled)[:, 1]
# w_rf = best_weights.get('w_rf', 0)
# w_xgb = best_weights.get('w_xgb', 0)
# w_lgbm = best_weights.get('w_lgbm', 0)
# w_cat = best_weights.get('w_cat', 0)
# blend_proba = (w_rf * rf_t + w_xgb * xgb_t + w_lgbm * lgbm_t + w_cat * cat_t)
# sub3 = pd.DataFrame({'appointment_id': testset_id, 'label_noshow': blend_proba})
# sub3.to_csv('results/submissions/submission_3.csv', index=False)
# print("submission_3.csv saved.")

# --- SUBMISSION 4: WEIGHTED BLEND V2 (OPTUNA) ---
# print("\n--- SUBMISSION 4 (WEIGHTED BLEND V2) GENERATING ---")
# rf_model_v2 = job.load('models/v2/random_forest_v2.pkl')
# xgb_model_v2 = job.load('models/v2/xgboost_v2.pkl')
# lgbm_model_v2 = job.load('models/v2/lightgbm_v2.pkl')
# catboost_model_v2 = job.load('models/v2/catboost_v2.pkl')
# best_weights_v2 = job.load('models/v2/best_blend_weights_v2.pkl')
# print(f"Weights loaded: {best_weights_v2}")

# # Get predictions from all models
# rf_t = np.clip(rf_model_v2.predict_proba(X_all_test_scaled)[:, 1], 0.005, 0.995)
# xgb_t = np.clip(xgb_model_v2.predict_proba(X_all_test_scaled)[:, 1], 0.005, 0.995)
# lgbm_t = np.clip(lgbm_model_v2.predict_proba(X_all_test_scaled)[:, 1], 0.005, 0.995)

# # CatBoost V2 native categorical DF format
# cat_cols = ['booking_channel', 'appointment_type', 'sex']
# num_test_scaled = X_all_test_scaled[:, 7:]
# df_cat = testset_x[cat_cols].reset_index(drop=True)
# num_col_names = [c for c in testset_x.columns if c not in cat_cols]
# df_num = pd.DataFrame(num_test_scaled, columns=num_col_names)
# X_final_cat = pd.concat([df_cat, df_num], axis=1)

# cat_t = np.clip(catboost_model_v2.predict_proba(X_final_cat)[:, 1], 0.005, 0.995)

# # Weighted Blend V2
# w_rf = best_weights_v2.get('w_rf', 0)
# w_xgb = best_weights_v2.get('w_xgb', 0)
# w_lgbm = best_weights_v2.get('w_lgbm', 0)
# w_cat = best_weights_v2.get('w_cat', 0)
# blend_proba_v2 = (w_rf * rf_t + w_xgb * xgb_t + w_lgbm * lgbm_t + w_cat * cat_t)
# blend_proba_v2 = np.clip(blend_proba_v2, 0.005, 0.995)

# sub4 = pd.DataFrame({'appointment_id': testset_id, 'label_noshow': blend_proba_v2})
# sub4.to_csv('results/submissions/submission_4.csv', index=False)
# print("submission_4.csv saved.")

# --- SUBMISSION 5: CATBOOST V2 (ISOTONIC CALIBRATED) ---
# print("\n--- SUBMISSION 5 (CATBOOST V2 CALIBRATED) GENERATING ---")

# catboost_model_v2 = job.load('models/v2/catboost_v2.pkl')

# # CatBoost V2 native categorical DF format
# cat_cols = ['booking_channel', 'appointment_type', 'sex']
# num_test_scaled = X_all_test_scaled[:, 7:]
# df_cat = testset_x[cat_cols].reset_index(drop=True)
# num_col_names = [c for c in testset_x.columns if c not in cat_cols]
# df_num = pd.DataFrame(num_test_scaled, columns=num_col_names)
# X_final_cat = pd.concat([df_cat, df_num], axis=1)

# cat_proba_v2 = np.clip(catboost_model_v2.predict_proba(X_final_cat)[:, 1], 0.005, 0.995)

# sub5 = pd.DataFrame({
#     'appointment_id': testset_id,
#     'label_noshow': cat_proba_v2
# })
# sub5.to_csv('results/submissions/submission_5.csv', index=False)
# print("submission_5.csv saved.")

# print("\nPROCESS COMPLETE. Submission 5 file ready!")

# --- SUBMISSION 6: WEIGHTED RANK BLEND V2 (OPTUNA OPTIMIZED) ---
# print("\n--- SUBMISSION 6 (WEIGHTED RANK BLEND V2) GENERATING ---")

# rf_model_v2 = job.load('models/v2/random_forest_v2.pkl')
# xgb_model_v2 = job.load('models/v2/xgboost_v2.pkl')
# lgbm_model_v2 = job.load('models/v2/lightgbm_v2.pkl')
# catboost_model_v2 = job.load('models/v2/catboost_v2.pkl')
# best_weights_rank_v2 = job.load('models/v2/best_weighted_rank_blend_weights_v2.pkl')

# print(f"Rank Weights loaded: {best_weights_rank_v2}")

# # 1. Get raw predictions
# rf_probs = np.clip(rf_model_v2.predict_proba(X_all_test_scaled)[:, 1], 0.005, 0.995)
# xgb_probs = np.clip(xgb_model_v2.predict_proba(X_all_test_scaled)[:, 1], 0.005, 0.995)
# lgbm_probs = np.clip(lgbm_model_v2.predict_proba(X_all_test_scaled)[:, 1], 0.005, 0.995)

# # CatBoost dataframe prep
# cat_cols = ['booking_channel', 'appointment_type', 'sex']
# num_test_scaled = X_all_test_scaled[:, 7:]
# df_cat = testset_x[cat_cols].reset_index(drop=True)
# num_col_names = [c for c in testset_x.columns if c not in cat_cols]
# df_num = pd.DataFrame(num_test_scaled, columns=num_col_names)
# X_final_cat = pd.concat([df_cat, df_num], axis=1)

# cat_probs = np.clip(catboost_model_v2.predict_proba(X_final_cat)[:, 1], 0.005, 0.995)

# # 2. Convert probabilities to rank values (within test set)
# rf_rank = pd.Series(rf_probs).rank(pct=True).values
# xgb_rank = pd.Series(xgb_probs).rank(pct=True).values
# lgbm_rank = pd.Series(lgbm_probs).rank(pct=True).values
# cat_rank = pd.Series(cat_probs).rank(pct=True).values

# # 3. Create weighted rank blend
# w_rf = best_weights_rank_v2.get('w_rf', 0)
# w_xgb = best_weights_rank_v2.get('w_xgb', 0)
# w_lgbm = best_weights_rank_v2.get('w_lgbm', 0)
# w_cat = best_weights_rank_v2.get('w_cat', 0)

# blend_rank_v2 = (w_rf * rf_rank + w_xgb * xgb_rank + w_lgbm * lgbm_rank + w_cat * cat_rank)
# blend_rank_v2 = np.clip(blend_rank_v2, 0.005, 0.995)

# sub6 = pd.DataFrame({
#     'appointment_id': testset_id,
#     'label_noshow': blend_rank_v2
# })
# sub6.to_csv('results/submissions/submission_6.csv', index=False)
# print("submission_6.csv saved.")

# print("\nPROCESS COMPLETE. Submission 6 (Rank Blend) file ready!")
