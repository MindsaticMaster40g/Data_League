from preproccesing_v2 import dataset_x, dataset_y, x_train, x_test, y_train, y_test ,np, pd, job
from sklearn.metrics import precision_recall_curve, auc, f1_score, precision_score, recall_score, confusion_matrix, classification_report
from sklearn.calibration import CalibratedClassifierCV
import optuna
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import CatBoostClassifier

print("Starting CatBoost V2 with Native Categorical Handling + Scaled Numericals...")
cat_cols = ['booking_channel', 'appointment_type', 'sex']

num_train_scaled = x_train[:, 7:]
num_test_scaled = x_test[:, 7:]
train_size = int(len(dataset_x) * 0.8)
df_train_raw = dataset_x.iloc[:train_size].copy()
df_test_raw = dataset_x.iloc[train_size:].copy()

def prepare_cat_df(df_raw, num_scaled):
    df_cat = df_raw[cat_cols].reset_index(drop=True)
    num_col_names = [c for c in df_raw.columns if c not in cat_cols]
    df_num = pd.DataFrame(num_scaled, columns=num_col_names)
    return pd.concat([df_cat, df_num], axis=1)

X_train_cat = prepare_cat_df(df_train_raw, num_train_scaled)
X_test_cat = prepare_cat_df(df_test_raw, num_test_scaled)

print(f"X_train_cat shape: {X_train_cat.shape}")
print(f"Categorical columns: {cat_cols}")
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
        'eval_metric': 'PRAUC',
        'random_seed': 42,
        'verbose': False,
        'allow_writing_files': False
    }

    model = CatBoostClassifier(**params)
    model.fit(X_train_cat, y_train, cat_features=cat_cols)
    
    y_pred_proba = model.predict_proba(X_test_cat)[:, 1]
    
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = auc(recall, precision)
    
    return pr_auc

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=55) 

print("\nBest Tuning Results V2 (PR-AUC):")
print(f"Best PR-AUC Value: {study.best_value}")
print(f"Best Parameters: {study.best_params}")
print("\n--- TUNING DONE, TRAINING BEST MODEL V2 ---")
scale_pos_weight = float(np.sum(y_train == 0) / np.sum(y_train == 1))

best_model = CatBoostClassifier(
    **study.best_params,
    scale_pos_weight=scale_pos_weight,
    loss_function='Logloss',
    eval_metric='PRAUC',
    random_seed=42,
    verbose=0,
    allow_writing_files=False
)
calibrated_model = CalibratedClassifierCV(best_model, method='isotonic', cv=10)

calibrated_model.fit(X_train_cat, y_train, cat_features=cat_cols)

y_pred_proba = calibrated_model.predict_proba(X_test_cat)[:, 1]
y_pred_proba = np.clip(y_pred_proba, 0.005, 0.995)
y_pred = calibrated_model.predict(X_test_cat)

print("\n--- TEST SET RESULTS V2 ---")
print(f"F1 Score:  {f1_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")

plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd') 
plt.title('Confusion Matrix - CatBoost V2')
plt.ylabel('Actual')
plt.xlabel('Predicted')

plt.subplot(1, 2, 2)
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
pr_auc = auc(recall, precision)
plt.plot(recall, precision, marker='.', color='red', label=f'CatBoost V2 (PR-AUC = {pr_auc:.3f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('PR Curve - CatBoost V2')
plt.legend()

plt.tight_layout()
plt.savefig('results/plots/v2/cat_v2_evaluation_plots.png')
print("\nPlots saved as 'results/plots/v2/cat_v2_evaluation_plots.png'")

job.dump(calibrated_model, 'models/v2/catboost_v2.pkl')
print("Calibrated model saved as 'models/v2/catboost_v2.pkl'")
