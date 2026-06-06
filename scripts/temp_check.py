import pandas as pd

orig = pd.read_csv('results/submissions/cat_submission_0.csv')
hak_v2 = pd.read_csv('results/submissions/cat_submission_0_hak_v2.csv')

diff = orig['label_noshow'] != hak_v2['label_noshow']
num_changed = diff.sum()

if num_changed > 0:
    changed_hak = hak_v2.loc[diff, 'label_noshow']
    changed_orig = orig.loc[diff, 'label_noshow']
    
    num_ones = (changed_hak == 1.0).sum()
    num_zeros = (changed_hak == 0.0).sum()

    print(f"Total changed rows: {num_changed}")
    print(f"Rows upgraded to 1.0: {num_ones}")
    print(f"Rows downgraded to 0.0: {num_zeros}")
    
    print("\n--- SAMPLE UPGRADES (>=0.95 -> 1.0) ---")
    upgrades = diff & (hak_v2['label_noshow'] == 1.0)
    if upgrades.sum() > 0:
        sample_up = pd.DataFrame({'Original': orig.loc[upgrades, 'label_noshow'], 'Hak_V2': 1.0})
        print(sample_up.head(3))
        
    print("\n--- SAMPLE DOWNGRADES (<=0.05 -> 0.0) ---")
    downgrades = diff & (hak_v2['label_noshow'] == 0.0)
    if downgrades.sum() > 0:
        sample_down = pd.DataFrame({'Original': orig.loc[downgrades, 'label_noshow'], 'Hak_V2': 0.0})
        print(sample_down.head(3))
else:
    print("NO DIFFERENCE FOUND! The files are identical.")
