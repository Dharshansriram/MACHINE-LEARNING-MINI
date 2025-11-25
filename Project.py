import pandas as pd import numpy as np from sklearn.model_selection import train_test_split from sklearn.preprocessing import LabelEncoder, StandardScaler 
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score 
import tensorflow as tf from tensorflow.keras.models import Sequential from tensorflow.keras.layers import LSTM, Dense, Dropout 
 
data = pd.read_csv("telco.csv") data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce") data.fillna(data.mean(), inplace=True) data.drop("customerID", axis=1, inplace=True) 
 
encoder = LabelEncoder() for col in data.select_dtypes(include="object"):     data[col] = encoder.fit_transform(data[col]) 
 
X = data.drop("Churn", axis=1) y = data["Churn"] 
 
scaler = StandardScaler() 
X_scaled = scaler.fit_transform(X) 
 
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42) 
 
X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1])) 
X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1])) 
 
model = Sequential() model.add(LSTM(64, return_sequences=True, input_shape=(1, X_train.shape[2]))) model.add(Dropout(0.3)) model.add(LSTM(32)) model.add(Dropout(0.3)) model.add(Dense(1, activation="sigmoid")) 
 
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"]) model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2) 
 
pred = (model.predict(X_test) > 0.5).astype("int32") 
 
print("Accuracy:", accuracy_score(y_test, pred)) print("Precision:", precision_score(y_test, pred)) print("Recall:", recall_score(y_test, pred)) print("F1:", f1_score(y_test, pred)) print("ROC AUC:", roc_auc_score(y_test, pred)) 
