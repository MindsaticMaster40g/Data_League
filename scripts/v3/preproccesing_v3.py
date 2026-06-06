import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import joblib as job

def preprocess_v3():
    print("=== PREPROCESSING V3 (UNIFIED) STARTING ===")
    
    # ╔══════════════════════════════════════════════╗
    # ║  1. DATA LOADING & MERGING (V1 BASE)         ║
    # ╚══════════════════════════════════════════════╝
    dataset = pd.read_csv('data/appointments_train.csv')
    testset = pd.read_csv('data/appointments_test.csv')
    patients = pd.read_csv('data/patients.csv')
    clinics = pd.read_csv('data/clinics.csv')

    dataset = dataset.merge(patients, on='patient_id', how='left')
    dataset = dataset.merge(clinics, on='clinic_id', how='left', suffixes=('', '_clinic'))
    testset = testset.merge(patients, on='patient_id', how='left')
    testset = testset.merge(clinics, on='clinic_id', how='left', suffixes=('', '_clinic'))
    dataset['appointment_datetime'] = pd.to_datetime(dataset['appointment_datetime'])
    testset['appointment_datetime'] = pd.to_datetime(testset['appointment_datetime'])
    dataset['booking_datetime'] = pd.to_datetime(dataset['booking_datetime'])
    testset['booking_datetime'] = pd.to_datetime(testset['booking_datetime'])

    # ╔══════════════════════════════════════════════╗
    # ║  2. PATIENT HISTORY (V2)                      ║
    # ╚══════════════════════════════════════════════╝
    dataset = dataset.sort_values(['patient_id', 'appointment_datetime'])
    dataset['patient_app_count'] = dataset.groupby('patient_id').cumcount()
    dataset['patient_noshow_count'] = dataset.groupby('patient_id')['label_noshow'].cumsum() - dataset['label_noshow']
    dataset['patient_noshow_rate'] = dataset['patient_noshow_count'] / dataset['patient_app_count'].replace(0, 1)

    # ╔══════════════════════════════════════════════╗
    # ║  3. BEHAVIOR STREAKS (V2: Streak Features)    ║
    # ╚══════════════════════════════════════════════╝
    dataset['Missed_Last_App'] = dataset.groupby('patient_id')['label_noshow'].shift(1).fillna(0)
    is_noshow = dataset['label_noshow'] == 1
    block = (dataset['label_noshow'] != dataset.groupby('patient_id')['label_noshow'].shift(1)).cumsum()
    dataset['Temp_Streak'] = (dataset.groupby(['patient_id', block]).cumcount() + 1) * is_noshow
    dataset['NoShow_Streak'] = dataset.groupby('patient_id')['Temp_Streak'].shift(1).fillna(0)
    patient_stats = dataset.groupby('patient_id').agg({
        'label_noshow': 'sum', 'patient_id': 'count'
    }).rename(columns={'label_noshow': 'nos_s', 'patient_id': 'app_s'})
    last_states = dataset.groupby('patient_id').last()[['label_noshow', 'Temp_Streak']].reset_index()
    last_states.rename(columns={'label_noshow': 'Missed_Last_App', 'Temp_Streak': 'NoShow_Streak'}, inplace=True)

    testset = testset.merge(patient_stats, on='patient_id', how='left').fillna(0)
    testset = testset.merge(last_states, on='patient_id', how='left')
    testset['Missed_Last_App'] = testset['Missed_Last_App'].fillna(0)
    testset['NoShow_Streak'] = testset['NoShow_Streak'].fillna(0)
    testset['patient_app_count'] = testset['app_s'] + testset.groupby('patient_id').cumcount()
    testset['patient_noshow_count'] = testset['nos_s']
    testset['patient_noshow_rate'] = testset['patient_noshow_count'] / testset['patient_app_count'].replace(0, 1)
    testset.drop(columns=['nos_s', 'app_s'], inplace=True, errors='ignore')
    dataset.drop(columns=['Temp_Streak'], inplace=True)

    # ╔══════════════════════════════════════════════╗
    # ║  4. SMS NaN HANDLING (V1)                     ║
    # ╚══════════════════════════════════════════════╝
    dataset.loc[dataset['sms_sent'] == 0, 'sms_lead_hours'] = dataset.loc[dataset['sms_sent'] == 0, 'sms_lead_hours'].fillna(-1)
    testset.loc[testset['sms_sent'] == 0, 'sms_lead_hours'] = testset.loc[testset['sms_sent'] == 0, 'sms_lead_hours'].fillna(-1)
    median_sms_lead = dataset.loc[dataset['sms_sent'] == 1, 'sms_lead_hours'].median()
    dataset.loc[dataset['sms_sent'] == 1, 'sms_lead_hours'] = dataset.loc[dataset['sms_sent'] == 1, 'sms_lead_hours'].fillna(median_sms_lead)
    testset.loc[testset['sms_sent'] == 1, 'sms_lead_hours'] = testset.loc[testset['sms_sent'] == 1, 'sms_lead_hours'].fillna(median_sms_lead)

    # ╔══════════════════════════════════════════════╗
    # ║  5. CYCLIC TIME FEATURES (V2)                 ║
    # ╚══════════════════════════════════════════════╝
    dataset['month'] = dataset['appointment_datetime'].dt.month
    dataset['day'] = dataset['appointment_datetime'].dt.day
    testset['month'] = testset['appointment_datetime'].dt.month
    testset['day'] = testset['appointment_datetime'].dt.day

    dataset['month_sin'] = np.sin(2 * np.pi * dataset['month'] / 12.0)
    dataset['month_cos'] = np.cos(2 * np.pi * dataset['month'] / 12.0)
    dataset['day_sin'] = np.sin(2 * np.pi * dataset['day'] / 31.0)
    dataset['day_cos'] = np.cos(2 * np.pi * dataset['day'] / 31.0)

    testset['month_sin'] = np.sin(2 * np.pi * testset['month'] / 12.0)
    testset['month_cos'] = np.cos(2 * np.pi * testset['month'] / 12.0)
    testset['day_sin'] = np.sin(2 * np.pi * testset['day'] / 31.0)
    testset['day_cos'] = np.cos(2 * np.pi * testset['day'] / 31.0)

    dataset.drop(columns=['month', 'day'], inplace=True)
    testset.drop(columns=['month', 'day'], inplace=True)

    # ╔══════════════════════════════════════════════╗
    # ║  6. HOUR GROUPING & COLD START (V3)           ║
    # ╚══════════════════════════════════════════════╝
    def group_hour(h):
        if h < 12: return 'Morning'
        elif h < 17: return 'Afternoon'
        else: return 'Evening'

    dataset['hour_group'] = dataset['appointment_hour'].apply(group_hour)
    testset['hour_group'] = testset['appointment_hour'].apply(group_hour)

    dataset['cold_start_evening_risk'] = ((dataset['hour_group'] == 'Evening').astype(int) * dataset['is_cold_start_clinic'])
    testset['cold_start_evening_risk'] = ((testset['hour_group'] == 'Evening').astype(int) * testset['is_cold_start_clinic'])

    # ╔══════════════════════════════════════════════════════════╗
    # ║  7. NEW "GRANDMASTER" FEATURES (V3 Unified)              ║
    # ╚══════════════════════════════════════════════════════════╝
    print("Adding Grandmaster features...")

    # 7.1 Clinic Pressure (Utilization Rate)
    dataset['utilization_rate'] = dataset['clinic_day_appt_count'] / (dataset['capacity_daily'] + 1)
    testset['utilization_rate'] = testset['clinic_day_appt_count'] / (testset['capacity_daily'] + 1)

    # 7.2 Economic Distance
    dataset['economic_distance'] = dataset['distance_km'] / (dataset['ses_score'] + 0.1)
    testset['economic_distance'] = testset['distance_km'] / (testset['ses_score'] + 0.1)

    # 7.3 Specialty Age Anomaly
    # Compute mean from train data (leakage-free)
    spec_age_means = dataset.groupby('specialty')['age'].mean()
    dataset['age_anomaly'] = dataset['age'] - dataset['specialty'].map(spec_age_means)
    testset['age_anomaly'] = testset['age'] - testset['specialty'].map(spec_age_means)
    dataset['age_anomaly'] = dataset['age_anomaly'].fillna(0)
    testset['age_anomaly'] = testset['age_anomaly'].fillna(0)

    # 7.4 Vulnerability Index
    dataset['vulnerability_index'] = (dataset['age'] + 1) * (dataset['chronic_count'] + 1) / (dataset['ses_score'] + 0.01)
    testset['vulnerability_index'] = (testset['age'] + 1) * (testset['chronic_count'] + 1) / (testset['ses_score'] + 0.01)

    # 7.5 Friction Score
    dataset['friction_score'] = dataset['distance_km'] * dataset['wait_mins_est']
    testset['friction_score'] = testset['distance_km'] * testset['wait_mins_est']

    # ╔══════════════════════════════════════════════════════════╗
    # ║  7B. ADDITIONAL "GRANDMASTER" FEATURES                   ║
    # ╚══════════════════════════════════════════════════════════╝
    print("Ek Adding Grandmaster features...")

    # 7B.1 Lead Time Flags

    dataset['is_same_day'] = (dataset['lead_time_hours'] < 24).astype(int)
    testset['is_same_day'] = (testset['lead_time_hours'] < 24).astype(int)
    dataset['is_long_wait'] = (dataset['lead_time_hours'] > 14 * 24).astype(int)
    testset['is_long_wait'] = (testset['lead_time_hours'] > 14 * 24).astype(int)

    # 7B.3 SMS Effectiveness Score
    dataset['sms_effective'] = ((dataset['sms_sent'] == 1) & (dataset['sms_lead_hours'] > 12)).astype(int)
    testset['sms_effective'] = ((testset['sms_sent'] == 1) & (testset['sms_lead_hours'] > 12)).astype(int)

    # 7B.4 DOW x Hour Group Risk
    dataset['dow_hour_group'] = dataset['appointment_dow'].astype(str) + '_' + dataset['hour_group']
    testset['dow_hour_group'] = testset['appointment_dow'].astype(str) + '_' + testset['hour_group']

    # 7B.5 Age Group
    age_bins = [0, 18, 35, 50, 65, 200]
    age_labels = ['Child', 'Young', 'Middle', 'Senior', 'Elderly']
    dataset['age_group'] = pd.cut(dataset['age'], bins=age_bins, labels=age_labels).astype(str)
    testset['age_group'] = pd.cut(testset['age'], bins=age_bins, labels=age_labels).astype(str)

    # ╔══════════════════════════════════════════════╗
    # ║  8. DATETIME CONVERSION                       ║
    # ╚══════════════════════════════════════════════╝
    dataset['appointment_datetime_num'] = dataset['appointment_datetime'].astype('int64') // 10**9
    dataset['booking_datetime_num'] = dataset['booking_datetime'].astype('int64') // 10**9
    testset['appointment_datetime_num'] = testset['appointment_datetime'].astype('int64') // 10**9
    testset['booking_datetime_num'] = testset['booking_datetime'].astype('int64') // 10**9

    # ╔══════════════════════════════════════════════╗
    # ║  9. TARGET ENCODING (V2)                      ║
    # ╚══════════════════════════════════════════════╝
    dataset = dataset.sort_values('appointment_datetime').reset_index(drop=True)
    train_size = int(len(dataset) * 0.8)
    train_temp = dataset.iloc[:train_size].copy()
    global_mean = train_temp['label_noshow'].mean()

    # Specialty Risk
    spec_means = train_temp.groupby('specialty')['label_noshow'].mean()
    dataset['specialty_risk'] = dataset['specialty'].map(spec_means).fillna(global_mean)
    testset['specialty_risk'] = testset['specialty'].map(spec_means).fillna(global_mean)

    # Clinic x DOW Risk
    clinic_dow_means = train_temp.groupby(['clinic_id', 'appointment_dow'])['label_noshow'].mean()
    dataset['clinic_dow_risk'] = dataset.set_index(['clinic_id', 'appointment_dow']).index.map(clinic_dow_means).fillna(global_mean)
    testset['clinic_dow_risk'] = testset.set_index(['clinic_id', 'appointment_dow']).index.map(clinic_dow_means).fillna(global_mean)

    # Area x DOW Risk (V2)
    area_dow_means = train_temp.groupby(['area_id', 'appointment_dow'])['label_noshow'].mean()
    dataset['area_dow_risk'] = dataset.set_index(['area_id', 'appointment_dow']).index.map(area_dow_means).fillna(global_mean)
    testset['area_dow_risk'] = testset.set_index(['area_id', 'appointment_dow']).index.map(area_dow_means).fillna(global_mean)

    # Clinic Overall No-Show Rate (Leakage-free)
    clinic_noshow_means = train_temp.groupby('clinic_id')['label_noshow'].mean()
    dataset['clinic_noshow_rate'] = dataset['clinic_id'].map(clinic_noshow_means).fillna(global_mean)
    testset['clinic_noshow_rate'] = testset['clinic_id'].map(clinic_noshow_means).fillna(global_mean)

    # ╔══════════════════════════════════════════════════════════╗
    # ║  9B. LOYALTY SCORE (Leakage-free — via train_temp)       ║
    # ╚══════════════════════════════════════════════════════════╝
    # Number of distinct clinics visited — only from train_temp patients
    loyalty_stats = train_temp.groupby('patient_id')['clinic_id'].nunique().rename('unique_clinics_visited')
    dataset['unique_clinics_visited'] = dataset['patient_id'].map(loyalty_stats).fillna(1)
    dataset['clinic_return_rate'] = 1.0 / dataset['unique_clinics_visited'].clip(lower=1)
    testset['unique_clinics_visited'] = testset['patient_id'].map(loyalty_stats).fillna(1)
    testset['clinic_return_rate'] = 1.0 / testset['unique_clinics_visited'].clip(lower=1)

    # ╔══════════════════════════════════════════════════════════╗
    # ║  9C. INTERACTION FEATURES                                ║
    # ╚══════════════════════════════════════════════════════════╝
    print("Adding interaction features...")

    # Risk x Distance: High no-show history + far distance → riskiest combination
    dataset['risk_distance_combo'] = dataset['patient_noshow_rate'] * dataset['distance_km']
    testset['risk_distance_combo'] = testset['patient_noshow_rate'] * testset['distance_km']

    # Vulnerability x Clinic Pressure
    dataset['vuln_utilization'] = dataset['vulnerability_index'] * dataset['utilization_rate']
    testset['vuln_utilization'] = testset['vulnerability_index'] * testset['utilization_rate']

    # Wait x No-Show History
    dataset['wait_noshow_risk'] = dataset['lead_time_hours'] * dataset['patient_noshow_rate']
    testset['wait_noshow_risk'] = testset['lead_time_hours'] * testset['patient_noshow_rate']

    # ╔══════════════════════════════════════════════╗
    # ║  10. CLEANUP & OUTPUT                          ║
    # ╚══════════════════════════════════════════════╝
    drop_cols = ['appointment_id', 'patient_id', 'appointment_datetime', 'booking_datetime', 'month', 'specialty_clinic']
    dataset.drop(columns=drop_cols, inplace=True, errors='ignore')
    testset_ids = testset['appointment_id']
    testset.drop(columns=drop_cols, inplace=True, errors='ignore')

    categorical_features = ['specialty', 'booking_channel', 'appointment_type', 'sex', 'hour_group', 'dow_hour_group', 'age_group']
    dataset[categorical_features] = dataset[categorical_features].fillna('Missing').astype(str)
    testset[categorical_features] = testset[categorical_features].fillna('Missing').astype(str)

    print(f"Preprocessing V3 (Unified) complete. Total columns: {len(dataset.columns)}")
    print(f"  SMS NaN remaining: {dataset['sms_lead_hours'].isna().sum()}")
    return dataset, testset, testset_ids, categorical_features

if __name__ == "__main__":
    train, test, ids, cats = preprocess_v3()
    train.to_csv('data/v3/train_v3.csv', index=False)
    test.to_csv('data/v3/test_v3.csv', index=False)
    print("V3 files saved to data/v3.")
