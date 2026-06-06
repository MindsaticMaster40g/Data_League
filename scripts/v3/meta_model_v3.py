import sys
import pandas as pd
import numpy as np
import joblib as job
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (precision_recall_curve, auc, f1_score,
                             precision_score, recall_score, confusion_matrix,
                             classification_report)
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings

warnings.filterwarnings('ignore')
os.makedirs('results/plots/v3', exist_ok=True)
os.makedirs('results/submissions', exist_ok=True)

print("=" * 60)
print("  META-MODEL STACKING (5-Fold OOF Based)")
print("=" * 60)

# ╔══════════════════════════════════════════════╗
# ║  1. LOAD SAVED DATA                           ║
# ╚══════════════════════════════════════════════╝
print("\n--- Loading saved data ---")

oof_df = pd.read_csv('models/v3/oof_predictions.csv')
test_fold_df = pd.read_csv('models/v3/test_fold_predictions.csv')

print(f"  OOF shape: {oof_df.shape}")
print(f"  Test fold shape: {test_fold_df.shape}")

y = oof_df['label_noshow'].values
oof_raw = oof_df['oof_pred'].values

print("\n--- Loading 5-fold models ---")
models = []
for i in range(1, 6):
    m = job.load(f'models/v3/catboost_v3_fold{i}.pkl')
    models.append(m)
    print(f"  ✅ Fold {i} model loaded")

test_fold_cols = [f'fold_{i}' for i in range(1, 6)]
test_preds_all = test_fold_df[test_fold_cols].values
testset_id = test_fold_df['appointment_id']

print(f"\n  OOF prediction distribution: min={oof_raw.min():.4f}, max={oof_raw.max():.4f}")
print(f"  Class distribution: 0={np.sum(y==0)}, 1={np.sum(y==1)}")

print("\n--- Creating meta-model features ---")

meta_train = pd.DataFrame({
    'oof_pred': oof_raw,
    'oof_pred_sq': oof_raw ** 2,
    'oof_pred_log': np.log(oof_raw + 1e-6),
    'oof_rank': pd.Series(oof_raw).rank(pct=True).values,
})

test_mean = test_preds_all.mean(axis=1)
test_std = test_preds_all.std(axis=1)

meta_test = pd.DataFrame({
    'oof_pred': test_mean,
    'oof_pred_sq': test_mean ** 2,
    'oof_pred_log': np.log(test_mean + 1e-6),
    'oof_rank': pd.Series(test_mean).rank(pct=True).values,
})

for i in range(5):
    meta_test[f'fold_{i+1}'] = test_preds_all[:, i]

meta_test['fold_std'] = test_std

print(f"  Meta-train shape: {meta_train.shape}")
print(f"  Meta-test shape:  {meta_test.shape}")

print("\n--- TRAINING META-MODEL (LogisticRegression) ---")

meta_model = LogisticRegression(
    C=1.0,
    max_iter=1000,
    solver='lbfgs',
    random_state=42
)
meta_model.fit(meta_train, y)

meta_oof_probs = meta_model.predict_proba(meta_train)[:, 1]
meta_oof_class = meta_model.predict(meta_train)

p_meta, r_meta, _ = precision_recall_curve(y, meta_oof_probs)
meta_prauc = auc(r_meta, p_meta)

print(f"  Meta-Model PR-AUC (train/OOF): {meta_prauc:.5f}")
print(f"  Comparison — Raw OOF PR-AUC: {auc(*precision_recall_curve(y, oof_raw)[1::-1]):.5f}")

meta_test_probs = meta_model.predict_proba(meta_test[meta_train.columns])[:, 1]

print("\n--- ISOTONIC + RANK CALIBRATION ---")

iso_meta = IsotonicRegression(y_min=0.005, y_max=0.995, out_of_bounds='clip')
iso_meta.fit(meta_oof_probs, y)

meta_test_isotonic = iso_meta.predict(meta_test_probs)

meta_test_rank = pd.Series(meta_test_isotonic).rank(pct=True).values
meta_test_rank = np.clip(meta_test_rank, 0.005, 0.995)

print(f"  Isotonic: min={meta_test_isotonic.min():.4f}, max={meta_test_isotonic.max():.4f}")
print(f"  Rank:     min={meta_test_rank.min():.4f}, max={meta_test_rank.max():.4f}")

print("\n" + "=" * 60)
print("  PERFORMANCE COMPARISON")
print("=" * 60)

p_raw, r_raw, _ = precision_recall_curve(y, oof_raw)
raw_prauc = auc(r_raw, p_raw)

iso_orig = job.load('models/v3/isotonic_calibrator.pkl')
oof_iso_orig = iso_orig.predict(oof_raw)
p_iso_orig, r_iso_orig, _ = precision_recall_curve(y, oof_iso_orig)
iso_orig_prauc = auc(r_iso_orig, p_iso_orig)

print(f"  Raw 5-Fold OOF PR-AUC:      {raw_prauc:.5f}")
print(f"  Isotonic (5-Fold) PR-AUC:    {iso_orig_prauc:.5f}")
print(f"  Meta-Model PR-AUC:           {meta_prauc:.5f}")

meta_f1 = f1_score(y, meta_oof_class)
meta_prec = precision_score(y, meta_oof_class)
meta_rec = recall_score(y, meta_oof_class)
print(f"\n  Meta-Model F1:       {meta_f1:.4f}")
print(f"  Meta-Model Precision: {meta_prec:.4f}")
print(f"  Meta-Model Recall:    {meta_rec:.4f}")
print(f"\n{classification_report(y, meta_oof_class)}")

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle('Meta-Model Stacking — Performance Analysis', fontsize=15, fontweight='bold')

axes[0].plot(r_raw, p_raw, color='gray', linestyle='--', linewidth=1.5, label=f'Raw OOF: {raw_prauc:.4f}')
axes[0].plot(r_iso_orig, p_iso_orig, color='blue', linewidth=1.5, label=f'Isotonic: {iso_orig_prauc:.4f}')
axes[0].plot(r_meta, p_meta, color='darkred', linewidth=2, label=f'Meta-Model: {meta_prauc:.4f}')
axes[0].set_title('PR Curve Comparison')
axes[0].set_xlabel('Recall')
axes[0].set_ylabel('Precision')
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

cm = confusion_matrix(y, meta_oof_class)
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=axes[1])
axes[1].set_title('Meta-Model Confusion Matrix')
axes[1].set_ylabel('Actual')
axes[1].set_xlabel('Predicted')

# Prediction distribution
axes[2].hist(meta_test_probs, bins=50, alpha=0.5, label='Meta Raw', color='orange')
axes[2].hist(meta_test_isotonic, bins=50, alpha=0.5, label='Meta Isotonic', color='red')
axes[2].set_title('Meta-Model Test Distribution')
axes[2].set_xlabel('Probability')
axes[2].set_ylabel('Frequency')
axes[2].legend()

plt.tight_layout()
plt.savefig('results/plots/v3/meta_model_plots.png', dpi=150, bbox_inches='tight')
print("\nPlot: results/plots/v3/meta_model_plots.png")

# ╔══════════════════════════════════════════════╗
# ║  7. SUBMISSIONS & MODEL KAYIT                ║
# ╚══════════════════════════════════════════════╝
sub_meta_rank = pd.DataFrame({'appointment_id': testset_id, 'label_noshow': meta_test_rank})
sub_meta_rank.to_csv('results/submissions/meta_v3_iso_rank.csv', index=False)

sub_meta_iso = pd.DataFrame({'appointment_id': testset_id, 'label_noshow': meta_test_isotonic})
sub_meta_iso.to_csv('results/submissions/meta_v3_isotonic.csv', index=False)

job.dump(meta_model, 'models/v3/meta_model.pkl')
job.dump(iso_meta, 'models/v3/meta_isotonic_calibrator.pkl')

print(f"\nSubmission files:")
print(f"  1) meta_v3_iso_rank.csv   (Meta + Isotonic + Rank)")
print(f"  2) meta_v3_isotonic.csv   (Meta + Isotonic)")
print(f"\nSaved models:")
print(f"  ✅ models/v3/meta_model.pkl")
print(f"  ✅ models/v3/meta_isotonic_calibrator.pkl")

print("\n" + "=" * 60)
print("  META-MODEL PIPELINE COMPLETE!")
print("=" * 60)
