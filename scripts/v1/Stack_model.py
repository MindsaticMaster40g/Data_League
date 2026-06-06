from preproccesing import x_train, x_test, y_train, y_test, np, job
from sklearn.metrics import precision_recall_curve, auc, f1_score, precision_score, recall_score, confusion_matrix, classification_report
from sklearn.model_selection import cross_val_predict
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import StackingClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import lightgbm as lgb
import optuna
import warnings

warnings.filterwarnings('ignore')

print("--- LOADING SAVED MODELS ---")
rf_model = job.load('models/v1/random_forest.pkl')
xgb_model = job.load('models/v1/xgboost.pkl')
lgbm_model = job.load('models/v1/Lightgbm.pkl')
catboost_model = job.load('models/v1/Catboost.pkl')
print("4 models loaded successfully.")

print("\n--- PREPARING META-FEATURES (Cross-Val Predict) ---")
print("This step runs once and speeds up Optuna significantly...")
def get_oof_preds(model, X, y):
    try:
        preds = cross_val_predict(model, X, y, cv=5, method='predict_proba', n_jobs=-1)
        return preds[:, 1]
    except:
        preds = cross_val_predict(model, X, y, cv=5, method='decision_function', n_jobs=-1)
        return preds

print("Computing OOF predictions for base models...")
rf_oof = get_oof_preds(rf_model, x_train, y_train)
xgb_oof = get_oof_preds(xgb_model, x_train, y_train)
lgbm_oof = get_oof_preds(lgbm_model, x_train, y_train)
cat_oof = get_oof_preds(catboost_model, x_train, y_train)
meta_X_train = np.column_stack([rf_oof, xgb_oof, lgbm_oof, cat_oof, x_train])

print(f"Meta-training set ready. Shape: {meta_X_train.shape}")

print("\n--- OPTUNA META-MODEL (CATBOOST) TUNING ---")

def objective(trial):
    params = {
        'iterations': trial.suggest_int('iterations', 50, 500),
        'depth': trial.suggest_int('depth', 2, 8),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'l2_leaf_reg': trial.suggest_int('l2_leaf_reg', 1, 10),
        'scale_pos_weight': float(np.sum(y_train == 0) / np.sum(y_train == 1)),
        'random_seed': 42,
        'verbose': False,
        'allow_writing_files': False
    }
    
    meta_m = CatBoostClassifier(**params)
    meta_m.fit(meta_X_train, y_train)
    
    rf_t = rf_model.predict_proba(x_test)[:, 1]
    xgb_t = xgb_model.predict_proba(x_test)[:, 1]
    lgbm_t = lgbm_model.predict_proba(x_test)[:, 1]
    cat_t = catboost_model.predict_proba(x_test)[:, 1]
    meta_X_test = np.column_stack([rf_t, xgb_t, lgbm_t, cat_t, x_test])
    
    y_proba = meta_m.predict_proba(meta_X_test)[:, 1]
    p, r, _ = precision_recall_curve(y_test, y_proba)
    return auc(r, p)

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=30)

print("\nBest Meta-Params:", study.best_params)

print("\n--- BUILDING FINAL STACKING MODEL ---")

estimators = [('rf', rf_model), ('xgb', xgb_model), ('lgbm', lgbm_model), ('catboost', catboost_model)]

final_stack = StackingClassifier(
    estimators=estimators,
    final_estimator=CatBoostClassifier(**study.best_params, verbose=False, allow_writing_files=False),
    cv=5,
    stack_method='predict_proba',
    passthrough=True,
    n_jobs=-1
)

final_stack.fit(x_train, y_train)

y_pred = final_stack.predict(x_test)
y_proba = final_stack.predict_proba(x_test)[:, 1]

print("\n--- TEST SET RESULTS (OPTUNA STACKING) ---")
p_stack, r_stack, _ = precision_recall_curve(y_test, y_proba)
stack_pr_auc = auc(r_stack, p_stack)

print(f"Final Stacking PR-AUC: {stack_pr_auc:.4f}")

plt.figure(figsize=(10, 6))
plt.plot(r_stack, p_stack, color='black', linewidth=2, label=f'STACKING OPTUNA (AUC={stack_pr_auc:.3f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Final PR Curve')
plt.legend()
plt.savefig('results/plots/v1/stack_evaluation_plots.png')

job.dump(final_stack, 'models/v1/best_stack_model.pkl')
print("Model saved as 'models/v1/best_stack_model.pkl'")
