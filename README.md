# 🏆 Data League 2026 - Kaggle Competition

![Kaggle Rank](https://img.shields.io/badge/Kaggle-Rank%2020-blue)
![Score](https://img.shields.io/badge/PR--AUC-0.5149-brightgreen)
![Models](https://img.shields.io/badge/Models-CatBoost%20%7C%20LightGBM-orange)

Welcome to the official repository for the Kaggle **Data League 2026** competition. This repository contains the end-to-end machine learning pipeline used to achieve a top 20 finish on the leaderboard under the username **Umay**, with a best Private PR-AUC score of **0.5149888** and Public PR-AUC of **0.5072380**.

---

## 🎯 Project Overview
The goal of this competition was to accurately predict whether a patient will show up for their medical appointment (No-Show prediction). This is a highly imbalanced classification problem where precision and recall are critical.

Our solution focuses on:
- Extensive feature engineering ("Grandmaster" features).
- Robust handling of temporal and behavioral data.
- Advanced ensembling techniques combining native probabilities, isotonic regression, and rank blending.

---

## 📊 Leaderboard & Results
We achieved **Rank 20** on the final leaderboard (an incredible jump of 29 places). 

### Best Submissions Highlights
*   **cat_submission_0_hak_v2.csv**: Public `0.5072` / Private `0.5149` (Final Selected)
*   **cat_submission_099.csv**: Public `0.5072` / Private `0.5149`
*   **cat_submission_101.csv**: Public `0.5072` / Private `0.5149`
*   **v3_weighted_rank_blend.csv**: Public `0.5032` / Private `0.5115`
*   **cat_submission_0_blended.csv**: Public `0.5074` / Private `0.5148`

---

## 🧠 Feature Engineering (The Secret Sauce)
The success of this model heavily relied on extracting deep behavioral patterns from the raw data.

1. **Behavior Streaks:**
   - Tracked consecutive no-shows (`NoShow_Streak`) and missed last appointments (`Missed_Last_App`).
2. **"Grandmaster" Features:**
   - `Utilization Rate (Clinic Pressure)`: Clinic's daily appointment load versus its total capacity.
   - `Economic Distance`: Distance to the clinic normalized by the patient's Socioeconomic Status (SES) score.
   - `Vulnerability Index`: A composite metric of Age, Chronic Conditions, and SES.
   - `Friction Score`: Distance to clinic multiplied by estimated wait time.
3. **Temporal & Cyclic Encoding:**
   - Sin/Cos transformations for `month` and `day`.
   - `Hour Grouping` combined with `Cold Start Clinic Risk` (especially for evening appointments).
4. **Target Encoding (Leakage-Free):**
   - Encoded risks for `Specialty`, `Clinic x DOW`, and `Area x DOW` using carefully partitioned train data.
5. **Loyalty Scores & Interactions:**
   - Evaluated clinic return rates and the interaction between distance and historical no-show rates (`risk_distance_combo`).

---

## 🏗️ Modeling Strategy
*   **Primary Models**: `CatBoostClassifier` (with built-in categorical handling) and `LightGBM`.
*   **Hyperparameter Tuning**: Automated via `Optuna` to maximize PR-AUC.
*   **Validation**: 5-Fold Stratified Cross-Validation.
*   **Ensembling**: 
    - Iso-Rank Blending.
    - Isotonic Regression for probability calibration.
    - Native Probability averaging across multiple tuned models.

---

## 🚀 How to Run (For Beginners)

Even if you have **0 software knowledge**, you can easily run this project! 
Check the `requirements.txt` file for a step-by-step English guide designed for both **Windows** and **Linux** users. It will walk you through creating a virtual environment and running the scripts.

Alternatively, follow these quick steps:
```bash
# 1. Clone the repository
git clone https://github.com/MindsaticMaster40g/Data_League.git
cd Data_League

# 2. Create and activate a virtual environment
python -m venv venv
# On Windows: venv\Scripts\activate
# On Linux: source venv/bin/activate

# 3. Install requirements
pip install -r requirements.txt

# 4. Run the main script
python scripts/v3/catboost_v3.py
```

---

## 📂 Repository Structure
*   `scripts/`: Contains all Python scripts (`v1`, `v2`, `v2.5`, `v3` progression).
    *   `v3/preproccesing_v3.py`: The final, unified data pipeline.
    *   `v3/catboost_v3_5fold.py`: The robust 5-fold training script.
*   `requirements.txt`: Python dependencies + Beginner Setup Guide.
*   `.gitignore`: Excludes large datasets, models, and cache files.

---
*Created automatically during the Kaggle Data League 2026 Competition.*
