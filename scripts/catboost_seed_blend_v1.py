import sys
import pandas as pd
import numpy as np
import joblib as job
from catboost import CatBoostClassifier

sys.path.append('scripts/v1')
from preproccesing import x_train, y_train, testset, testset_id, scaler

print("--- CATBOOST V1 SEED BLENDING STARTING ---")
testset_scaled = scaler.transform(testset)
print("Loading best CatBoost model...")
original_model = job.load('models/v1/Catboost.pkl')
best_params = original_model.get_params()

print(f"Optimal Parameters: {best_params}")
seeds = [i for i in range(1000) if i != 42]

try:
    print("Loading existing Seed 42 submission (cat_submission_0.csv)...")
    base_sub = pd.read_csv('results/submissions/cat_submission_0.csv')
    blended_probs = base_sub['label_noshow'].values.copy()
except FileNotFoundError:
    print("WARNING: cat_submission_0.csv not found, starting from scratch!")
    blended_probs = np.zeros(len(testset_scaled))
for i, seed in enumerate(seeds):
    print(f"\n[{i+1}/{len(seeds)}] Training model... (Seed: {seed})")
    
    current_params = best_params.copy()
    current_params['random_seed'] = seed
    
    model = CatBoostClassifier(**current_params)
    model.fit(x_train, y_train, verbose=100) # verbose=100 to avoid wall of text
    
    probs = model.predict_proba(testset_scaled)[:, 1]
    
    probs = np.clip(probs, 0.005, 0.995)
    

    blended_probs += probs
    print(f"Seed {seed} predictions added.")
blended_probs /= (len(seeds) + 1)

print("\nAll models trained and blended! Saving results...")
sub = pd.DataFrame({
    'appointment_id': testset_id,
    'label_noshow': blended_probs
})
sub.to_csv('results/submissions/cat_submission_0_blended.csv', index=False)
print("Process complete! 'results/submissions/cat_submission_0_blended.csv' file ready.")
