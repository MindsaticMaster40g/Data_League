import sys
import os
import time
import pandas as pd
import numpy as np
import joblib as job
from catboost import CatBoostClassifier
from sklearn.model_selection import KFold
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (precision_recall_curve, auc, f1_score, 
                             precision_score, recall_score, confusion_matrix, 
                             classification_report)
import optuna
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')
sys.path.append('scripts/v3')
from preproccesing_v3 import preprocess_v3

# Directory check
os.makedirs('models/v3', exist_ok=True)
os.makedirs('results/plots/v3', exist_ok=True)
os.makedirs('results/submissions', exist_ok=True)

print("=" * 60)
print("  5-FOLD CATBOOST + OPTUNA + ISOTONIC + RANK")
print("=" * 60)

# ╔══════════════════════════════════════════════╗
# ║  1. DATA PREPARATION                          ║
# ╚══════════════════════════════════════════════╝
dataset, testset, testset_id, cat_features = preprocess_v3()

X = dataset.drop(columns=['label_noshow'])
y = dataset['label_noshow'].values

print(f"\nTotal data: {len(X)}, Test set: {len(testset)}")
print(f"Feature count: {X.shape[1]}")
print(f"Categorical features ({len(cat_features)}): {cat_features}")
print(f"Class distribution: 0={np.sum(y==0)}, 1={np.sum(y==1)} (Ratio: 1:{np.sum(y==0)/np.sum(y==1):.1f})")

# ╔══════════════════════════════════════════════╗
# ║  2. OPTUNA OBJECTIVE                         ║
# ╚══════════════════════════════════════════════╝
def create_objective(X_tr, y_tr, X_vl, y_vl, cats):
    scale_pos = float(np.sum(y_tr == 0) / np.sum(y_tr == 1))
    
    def objective(trial):
        params = {
            'iterations': 3000,
            'depth': trial.suggest_int('depth', 4, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'random_strength': trial.suggest_float('random_strength', 1e-9, 10, log=True),
            'bagging_temperature': trial.suggest_float('bagging_temperature', 0, 1),
            'border_count': trial.suggest_int('border_count', 32, 255),
            'l2_leaf_reg': trial.suggest_int('l2_leaf_reg', 2, 30),
            'scale_pos_weight': scale_pos,
            'loss_function': 'Logloss',
            'eval_metric': 'PRAUC',
            'random_seed': 42,
            'verbose': False,
            'allow_writing_files': False,
            'cat_features': cats
        }
        model = CatBoostClassifier(**params)
        model.fit(X_tr, y_tr, eval_set=(X_vl, y_vl), early_stopping_rounds=100)

        trial.set_user_attr('best_iteration', model.get_best_iteration())
        preds = model.predict_proba(X_vl)[:, 1]
        p, r, _ = precision_recall_curve(y_vl, preds)
        return auc(r, p)
    
    return objective

# ╔══════════════════════════════════════════════╗
# ║  3. FEATURE IMPORTANCE (Pre-Analysis)           ║
# ╚══════════════════════════════════════════════╝
print("\n--- FEATURE IMPORTANCE PRE-ANALYSIS ---")
kf_pre = KFold(n_splits=5, shuffle=False)
pre_train_idx, pre_val_idx = next(iter(kf_pre.split(X)))

pre_model = CatBoostClassifier(
    iterations=300, depth=6, learning_rate=0.05,
    loss_function='Logloss', eval_metric='PRAUC',
    random_seed=42, verbose=False, allow_writing_files=False,
    cat_features=cat_features,
    scale_pos_weight=float(np.sum(y[pre_train_idx] == 0) / np.sum(y[pre_train_idx] == 1))
)
pre_model.fit(X.iloc[pre_train_idx], y[pre_train_idx], 
              eval_set=(X.iloc[pre_val_idx], y[pre_val_idx]), early_stopping_rounds=50)

feat_imp = pd.DataFrame({
    'feature': X.columns,
    'importance': pre_model.get_feature_importance()
}).sort_values('importance', ascending=False)

print("\nTOP 20 FEATURES:")
for i, row in feat_imp.head(20).iterrows():
    print(f"  {row['feature']:30s} → {row['importance']:.2f}")

zero_feats = feat_imp[feat_imp['importance'] == 0]['feature'].tolist()
drop_features = [f for f in zero_feats if f not in cat_features]
if drop_features:
    print(f"\n⚠️ Dropped features (importance=0): {drop_features}")
    X = X.drop(columns=drop_features)
    testset = testset.drop(columns=drop_features, errors='ignore')
else:
    print("\n✅ All features active, no pruning needed.")

cat_features = [c for c in cat_features if c in X.columns]
print(f"Final feature count: {X.shape[1]}")

# ╔══════════════════════════════════════════════╗
# ║  4. 5-FOLD: PER-FOLD OPTUNA + TRAINING        ║
# ╚══════════════════════════════════════════════╝
print("\n" + "=" * 60)
print("  5-FOLD CROSS-VALIDATION (Per-Fold Optuna)")
print("=" * 60)

kf = KFold(n_splits=5, shuffle=False)

oof_preds = np.zeros(len(X))
oof_classes = np.zeros(len(X))
test_preds_all = np.zeros((len(testset), 5))
fold_scores = []
fold_best_params = []
fold_best_iters = []
total_start = time.time()

for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X)):
    fold_start = time.time()
    
    print(f"\n{'='*60}")
    print(f"  FOLD {fold_idx + 1}/5")
    print(f"{'='*60}")
    
    X_tr, y_tr = X.iloc[train_idx], y[train_idx]
    X_vl, y_vl = X.iloc[val_idx], y[val_idx]
    
    spw = float(np.sum(y_tr == 0) / np.sum(y_tr == 1))
    
    print(f"  Train: {len(train_idx):,} | Validation: {len(val_idx):,}")
    print(f"  Train No-Show rate: {y_tr.mean():.4f} | scale_pos_weight: {spw:.2f}")
    
    # --- PER-FOLD OPTUNA ---
    print(f"\n  [Optuna] 55 trials starting...")
    optuna_start = time.time()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='maximize')
    study.optimize(create_objective(X_tr, y_tr, X_vl, y_vl, cat_features), n_trials=55)
    optuna_elapsed = time.time() - optuna_start
    
    bp = study.best_params
    best_iter = study.best_trial.user_attrs.get('best_iteration', 500)
    fold_best_params.append(bp)
    fold_best_iters.append(best_iter)
    
    print(f"  [Optuna] Duration: {optuna_elapsed/60:.1f} min")
    print(f"  [Optuna] Best PR-AUC: {study.best_value:.5f}")
    print(f"  [Optuna] Parameters:")
    print(f"           depth={bp['depth']}, learning_rate={bp['learning_rate']:.5f}")
    print(f"           l2_leaf_reg={bp['l2_leaf_reg']}, border_count={bp['border_count']}")
    print(f"           random_strength={bp['random_strength']:.6f}")
    print(f"           bagging_temperature={bp['bagging_temperature']:.4f}")
    print(f"           best_iteration={best_iter}")
    
    # --- FINAL MODEL ---
    print(f"\n  [Model] Training final model (iterations={best_iter})...")
    model = CatBoostClassifier(
        **bp,
        iterations=best_iter,
        scale_pos_weight=spw,
        loss_function='Logloss',
        eval_metric='PRAUC',
        random_seed=42 + fold_idx,
        verbose=200,
        allow_writing_files=False,
        cat_features=cat_features
    )
    model.fit(X_tr, y_tr)
    
    # OOF predictions
    val_proba = model.predict_proba(X_vl)[:, 1]
    val_class = model.predict(X_vl)
    oof_preds[val_idx] = val_proba
    oof_classes[val_idx] = val_class
    
    # Test predictions
    test_proba = model.predict_proba(testset)[:, 1]
    test_preds_all[:, fold_idx] = test_proba
    
    # Fold Score
    p, r, _ = precision_recall_curve(y_vl, val_proba)
    fold_prauc = auc(r, p)
    fold_scores.append(fold_prauc)
    
    f1 = f1_score(y_vl, val_class)
    prec = precision_score(y_vl, val_class)
    rec = recall_score(y_vl, val_class)
    fold_elapsed = time.time() - fold_start
    
    print(f"\n  ┌─────────────────────────────────────────┐")
    print(f"  │  FOLD {fold_idx + 1} RESULTS                      │")
    print(f"  ├─────────────────────────────────────────┤")
    print(f"  │  PR-AUC:    {fold_prauc:.5f}                     │")
    print(f"  │  F1 Score:  {f1:.4f}                      │")
    print(f"  │  Precision: {prec:.4f}                      │")
    print(f"  │  Recall:    {rec:.4f}                      │")
    print(f"  │  Duration:      {fold_elapsed/60:.1f} min                       │")
    print(f"  └─────────────────────────────────────────┘")
    
    # Save fold model
    job.dump(model, f'models/v3/catboost_v3_fold{fold_idx + 1}.pkl')
    print(f"  Model saved: models/v3/catboost_v3_fold{fold_idx + 1}.pkl")

total_elapsed = time.time() - total_start

# ╔══════════════════════════════════════════════╗
# ║  5. OOF OVERALL RESULTS                       ║
# ╚══════════════════════════════════════════════╝
print(f"\n{'='*60}")
print(f"  5-FOLD OVERALL RESULTS (Total time: {total_elapsed/60:.1f} min)")
print(f"{'='*60}")
print(f"\nPer-fold PR-AUC:")
for i, s in enumerate(fold_scores):
    print(f"  Fold {i+1}: {s:.5f} (best_iter: {fold_best_iters[i]})")
print(f"  Mean: {np.mean(fold_scores):.5f} (±{np.std(fold_scores):.5f})")

p_oof, r_oof, _ = precision_recall_curve(y, oof_preds)
oof_prauc = auc(r_oof, p_oof)
oof_f1 = f1_score(y, oof_classes)
oof_prec = precision_score(y, oof_classes)
oof_rec = recall_score(y, oof_classes)

print(f"\nOOF (Out-of-Fold) Combined Scores:")
print(f"  PR-AUC:    {oof_prauc:.5f}")
print(f"  F1 Score:  {oof_f1:.4f}")
print(f"  Precision: {oof_prec:.4f}")
print(f"  Recall:    {oof_rec:.4f}")
print(f"\n{classification_report(y, oof_classes)}")

# ╔══════════════════════════════════════════════════════════╗
# ║  6. ISOTONIC CALIBRATION                                ║
# ╚══════════════════════════════════════════════════════════╝
print("--- ISOTONIC CALIBRATION ---")
iso_reg = IsotonicRegression(y_min=0.005, y_max=0.995, out_of_bounds='clip')
iso_reg.fit(oof_preds, y)

test_mean_probs = test_preds_all.mean(axis=1)
test_isotonic = iso_reg.predict(test_mean_probs)

oof_isotonic = iso_reg.predict(oof_preds)
p_iso, r_iso, _ = precision_recall_curve(y, oof_isotonic)
iso_prauc = auc(r_iso, p_iso)
print(f"  OOF PR-AUC (Isotonic): {iso_prauc:.5f} (Raw: {oof_prauc:.5f})")

# ╔══════════════════════════════════════════════╗
# ║  7. RANK CALIBRATION                          ║
# ╚══════════════════════════════════════════════╝
print("\n--- RANK CALIBRATION (on top of Isotonic) ---")
test_ranks = pd.Series(test_isotonic).rank(pct=True).values
test_ranks = np.clip(test_ranks, 0.005, 0.995)
print(f"  Rank: min={test_ranks.min():.4f}, max={test_ranks.max():.4f}, mean={test_ranks.mean():.4f}")

# ╔══════════════════════════════════════════════════════════╗
# ║  8. SAVING FOR META-MODEL                           ║
# ╚══════════════════════════════════════════════════════════╝
print("\n--- SAVING FOR META-MODEL ---")

# OOF predictions (critical for stacking/meta model)
oof_df = pd.DataFrame({
    'oof_pred': oof_preds,
    'oof_class': oof_classes,
    'oof_isotonic': oof_isotonic,
    'label_noshow': y
})
oof_df.to_csv('models/v3/oof_predictions.csv', index=False)

# Test predictions (per fold)
test_fold_df = pd.DataFrame(test_preds_all, columns=[f'fold_{i+1}' for i in range(5)])
test_fold_df['mean_prob'] = test_mean_probs
test_fold_df['isotonic'] = test_isotonic
test_fold_df['rank'] = test_ranks
test_fold_df['appointment_id'] = testset_id.values
test_fold_df.to_csv('models/v3/test_fold_predictions.csv', index=False)

# Feature importance
feat_imp.to_csv('models/v3/feature_importance.csv', index=False)

# Fold parameters
fold_info = pd.DataFrame(fold_best_params)
fold_info['best_iteration'] = fold_best_iters
fold_info['fold_prauc'] = fold_scores
fold_info.to_csv('models/v3/fold_params.csv', index=False)

# Isotonic calibrator
job.dump(iso_reg, 'models/v3/isotonic_calibrator.pkl')

print("  ✅ models/v3/oof_predictions.csv         (OOF predictions)")
print("  ✅ models/v3/test_fold_predictions.csv    (Test fold predictions)")
print("  ✅ models/v3/feature_importance.csv       (Feature importance)")
print("  ✅ models/v3/fold_params.csv              (Fold parameters)")
print("  ✅ models/v3/isotonic_calibrator.pkl      (Isotonic model)")
print("  ✅ models/v3/catboost_v3_fold[1-5].pkl    (5 CatBoost model)")

# ╔══════════════════════════════════════════════════════════╗
# ║  9. PLOTS (3x2 Panel)                                   ║
# ╚══════════════════════════════════════════════════════════╝
fig, axes = plt.subplots(2, 3, figsize=(22, 12))
fig.suptitle('CatBoost V3 — 5-Fold + Isotonic + Rank', fontsize=16, fontweight='bold')

# Confusion Matrix
cm = confusion_matrix(y, oof_classes)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
axes[0, 0].set_title('Confusion Matrix (OOF)')
axes[0, 0].set_ylabel('Actual')
axes[0, 0].set_xlabel('Predicted')

# PR Curve
axes[0, 1].plot(r_oof, p_oof, color='gray', linewidth=1.5, linestyle='--', label=f'Raw: {oof_prauc:.4f}')
axes[0, 1].plot(r_iso, p_iso, color='darkred', linewidth=2, label=f'Isotonic: {iso_prauc:.4f}')
axes[0, 1].set_title('PR Curve: Raw vs Isotonic')
axes[0, 1].set_xlabel('Recall')
axes[0, 1].set_ylabel('Precision')
axes[0, 1].legend(fontsize=11)
axes[0, 1].grid(True, alpha=0.3)

# Fold Bar Chart
colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0']
bars = axes[0, 2].bar(range(1, 6), fold_scores, color=colors)
axes[0, 2].axhline(np.mean(fold_scores), color='red', linestyle='--', linewidth=2, 
                    label=f'Ort: {np.mean(fold_scores):.4f}')
for bar, score in zip(bars, fold_scores):
    axes[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                    f'{score:.4f}', ha='center', fontsize=9, fontweight='bold')
axes[0, 2].set_title('Fold PR-AUC Scores')
axes[0, 2].set_xlabel('Fold')
axes[0, 2].set_ylabel('PR-AUC')
axes[0, 2].legend()

# Feature Importance (Top 15)
top_feat = feat_imp.head(15)
axes[1, 0].barh(top_feat['feature'][::-1], top_feat['importance'][::-1], color='teal')
axes[1, 0].set_title('Top 15 Feature Importance')
axes[1, 0].set_xlabel('Importance')

# Calibration Distribution
axes[1, 1].hist(test_mean_probs, bins=50, alpha=0.5, label='Raw', color='blue')
axes[1, 1].hist(test_isotonic, bins=50, alpha=0.5, label='Isotonic', color='red')
axes[1, 1].set_title('Prediction Distribution')
axes[1, 1].set_xlabel('Probability')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].legend()

# Summary Table
metrics_data = [
    ['OOF PR-AUC (Raw)', f'{oof_prauc:.5f}'],
    ['OOF PR-AUC (Isotonic)', f'{iso_prauc:.5f}'],
    ['F1 Score', f'{oof_f1:.4f}'],
    ['Precision', f'{oof_prec:.4f}'],
    ['Recall', f'{oof_rec:.4f}'],
    ['Fold Ort. PR-AUC', f'{np.mean(fold_scores):.5f}'],
    ['Feature Count', f'{X.shape[1]}'],
    ['Total Time', f'{total_elapsed/60:.1f} min']
]
axes[1, 2].axis('off')
table = axes[1, 2].table(cellText=metrics_data, colLabels=['Metric', 'Value'],
                         loc='center', cellLoc='center', colWidths=[0.5, 0.3])
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 1.8)
axes[1, 2].set_title('Performance Summary', fontsize=13, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('results/plots/v3/catboost_v3_5fold_plots.png', dpi=150, bbox_inches='tight')
print("\nPlot: results/plots/v3/catboost_v3_5fold_plots.png")

# ╔══════════════════════════════════════════════╗
# ║  10. SUBMISSIONS                              ║
# ╚══════════════════════════════════════════════╝
sub_rank = pd.DataFrame({'appointment_id': testset_id, 'label_noshow': test_ranks})
sub_rank.to_csv('results/submissions/cat_v3_5fold_iso_rank.csv', index=False)

sub_iso = pd.DataFrame({'appointment_id': testset_id, 'label_noshow': test_isotonic})
sub_iso.to_csv('results/submissions/cat_v3_5fold_isotonic.csv', index=False)

print(f"\nSubmission files:")
print(f"  1) cat_v3_5fold_iso_rank.csv   (Isotonic + Rank)")
print(f"  2) cat_v3_5fold_isotonic.csv   (Isotonic)")

print("\n" + "=" * 60)
print("  PIPELINE COMPLETE!")
print("=" * 60)
