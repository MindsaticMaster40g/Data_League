import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
import joblib as job
dataset = pd.read_csv('data/appointments_train.csv')
testset = pd.read_csv('data/appointments_test.csv')
patients = pd.read_csv('data/patients.csv')
clinics = pd.read_csv('data/clinics.csv')
dataset = dataset.merge(patients, on='patient_id', how='left')
dataset = dataset.merge(clinics, on='clinic_id', how='left', suffixes=('', '_clinic'))
testset = testset.merge(patients, on='patient_id', how='left')
testset = testset.merge(clinics, on='clinic_id', how='left', suffixes=('', '_clinic'))

# --- PATIENT HISTORY CALCULATION ---
dataset['appointment_datetime'] = pd.to_datetime(dataset['appointment_datetime'])
testset['appointment_datetime'] = pd.to_datetime(testset['appointment_datetime'])

# Train History
dataset = dataset.sort_values(['patient_id', 'appointment_datetime'])
dataset['patient_app_count'] = dataset.groupby('patient_id').cumcount()
dataset['patient_noshow_count'] = dataset.groupby('patient_id')['label_noshow'].cumsum() - dataset['label_noshow']
dataset['patient_noshow_rate'] = dataset['patient_noshow_count'] / dataset['patient_app_count'].replace(0, 1)

# --- BEHAVIOR STREAKS (STREAK & LAST APP) ---
dataset['Missed_Last_App'] = dataset.groupby('patient_id')['label_noshow'].shift(1).fillna(0)

is_noshow = dataset['label_noshow'] == 1
block = (dataset['label_noshow'] != dataset.groupby('patient_id')['label_noshow'].shift(1)).cumsum()
dataset['Temp_Streak'] = (dataset.groupby(['patient_id', block]).cumcount() + 1) * is_noshow
dataset['NoShow_Streak'] = dataset.groupby('patient_id')['Temp_Streak'].shift(1).fillna(0)

# Test History (based on train data)
patient_stats = dataset.groupby('patient_id').agg({
    'label_noshow': 'sum', 
    'patient_id': 'count'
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

testset.drop(columns=['nos_s', 'app_s'], inplace=True)
dataset.drop(columns=['Temp_Streak'], inplace=True)
testset_id = testset['appointment_id']
dataset.drop(columns=['appointment_id', 'patient_id'], inplace=True)
testset.drop(columns=['appointment_id', 'patient_id'], inplace=True)
dataset.loc[dataset['sms_sent'] == 0, 'sms_lead_hours'] = dataset.loc[dataset['sms_sent'] == 0, 'sms_lead_hours'].fillna(-1)
testset.loc[testset['sms_sent'] == 0, 'sms_lead_hours'] = testset.loc[testset['sms_sent'] == 0, 'sms_lead_hours'].fillna(-1)
median_sms_lead = dataset.loc[dataset['sms_sent'] == 1, 'sms_lead_hours'].median()
dataset.loc[dataset['sms_sent'] == 1, 'sms_lead_hours'] = dataset.loc[dataset['sms_sent'] == 1, 'sms_lead_hours'].fillna(median_sms_lead)
testset.loc[testset['sms_sent'] == 1, 'sms_lead_hours'] = testset.loc[testset['sms_sent'] == 1, 'sms_lead_hours'].fillna(median_sms_lead)
dataset['month'] = dataset['appointment_datetime'].dt.month
dataset['day'] = dataset['appointment_datetime'].dt.day
testset['month'] = testset['appointment_datetime'].dt.month
testset['day'] = testset['appointment_datetime'].dt.day

# --- CYCLIC TIME FEATURES ---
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

dataset['appointment_datetime'] = dataset['appointment_datetime'].astype('int64') // 10**9
dataset['booking_datetime'] = pd.to_datetime(dataset['booking_datetime']).astype('int64') // 10**9
testset['appointment_datetime'] = testset['appointment_datetime'].astype('int64') // 10**9
testset['booking_datetime'] = pd.to_datetime(testset['booking_datetime']).astype('int64') // 10**9

# --- GLOBAL SORTING (for Time-Split) ---
dataset = dataset.sort_values('appointment_datetime').reset_index(drop=True)

train_size = int(len(dataset) * 0.8)
train_temp = dataset.iloc[:train_size].copy()

global_mean = train_temp['label_noshow'].mean()
specialty_means = train_temp.groupby('specialty')['label_noshow'].mean()
dataset['specialty_risk'] = dataset['specialty'].map(specialty_means).fillna(global_mean)
testset['specialty_risk'] = testset['specialty'].map(specialty_means).fillna(global_mean)

clinic_dow_means = train_temp.groupby(['clinic_id', 'appointment_dow'])['label_noshow'].mean()
dataset['clinic_dow_risk'] = dataset.set_index(['clinic_id', 'appointment_dow']).index.map(clinic_dow_means).fillna(global_mean)
testset['clinic_dow_risk'] = testset.set_index(['clinic_id', 'appointment_dow']).index.map(clinic_dow_means).fillna(global_mean)

area_dow_means = train_temp.groupby(['area_id', 'appointment_dow'])['label_noshow'].mean()
dataset['area_dow_risk'] = dataset.set_index(['area_id', 'appointment_dow']).index.map(area_dow_means).fillna(global_mean)
testset['area_dow_risk'] = testset.set_index(['area_id', 'appointment_dow']).index.map(area_dow_means).fillna(global_mean)

dataset_x = dataset.drop(columns=['label_noshow', 'specialty', 'specialty_clinic', 'clinic_id'])
dataset_y = dataset['label_noshow']
testset_x = testset.drop(columns=['specialty', 'specialty_clinic', 'clinic_id'])

categorical_columns = ['booking_channel', 'appointment_type', 'sex']
ct = ColumnTransformer(transformers=[('encoder',OneHotEncoder(handle_unknown='ignore', sparse_output=False),categorical_columns)],remainder='passthrough')

dataset_x_processed = np.array(ct.fit_transform(dataset_x))
testset_processed = np.array(ct.transform(testset_x)) 
x_train, x_test, y_train, y_test = train_test_split(dataset_x_processed, dataset_y, test_size=0.2, shuffle=False, random_state=42)

scaler = StandardScaler()
scaler.fit(x_train, y_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

job.dump(scaler,'models/v2/scaler_v2.pkl')
