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

dataset.drop(columns=['appointment_id', 'patient_id', 'clinic_id'], inplace=True)
testset_id = testset['appointment_id']
testset.drop(columns=['patient_id', 'clinic_id'], inplace=True)

dataset.loc[dataset['sms_sent'] == 0, 'sms_lead_hours'] = dataset.loc[dataset['sms_sent'] == 0, 'sms_lead_hours'].fillna(-1)
testset.loc[testset['sms_sent'] == 0, 'sms_lead_hours'] = testset.loc[testset['sms_sent'] == 0, 'sms_lead_hours'].fillna(-1)

median_sms_lead = dataset.loc[dataset['sms_sent'] == 1, 'sms_lead_hours'].median()

dataset.loc[dataset['sms_sent'] == 1, 'sms_lead_hours'] = dataset.loc[dataset['sms_sent'] == 1, 'sms_lead_hours'].fillna(median_sms_lead)
testset.loc[testset['sms_sent'] == 1, 'sms_lead_hours'] = testset.loc[testset['sms_sent'] == 1, 'sms_lead_hours'].fillna(median_sms_lead)

dataset['appointment_datetime'] = pd.to_datetime(dataset['appointment_datetime']).astype('int64') // 10**9
dataset['booking_datetime'] = pd.to_datetime(dataset['booking_datetime']).astype('int64') // 10**9
testset['appointment_datetime'] = pd.to_datetime(testset['appointment_datetime']).astype('int64') // 10**9
testset['booking_datetime'] = pd.to_datetime(testset['booking_datetime']).astype('int64') // 10**9

dataset = dataset.sort_values('appointment_datetime').reset_index(drop=True)

dataset_x = dataset.drop(columns=['label_noshow', 'specialty_clinic'])
dataset_y = dataset['label_noshow']
testset_x = testset.drop(columns=['specialty_clinic'])

categorical_columns = ['specialty', 'booking_channel', 'appointment_type', 'sex']
ct = ColumnTransformer(transformers=[('encoder',OneHotEncoder(handle_unknown='ignore'),categorical_columns)],remainder='passthrough')

dataset_x = np.array(ct.fit_transform(dataset_x))
testset = np.array(ct.transform(testset_x)) 

x_train,x_test,y_train,y_test = train_test_split(dataset_x,dataset_y,test_size=0.2,shuffle=False,random_state=42)

scaler = StandardScaler()
scaler.fit(x_train,y_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

# job.dump(scaler, 'models/v1/scaler.pkl')