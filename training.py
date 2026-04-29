from flask import Flask, session, jsonify, request
import pandas as pd
import numpy as np
import pickle
import os
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import json

###################Load config.json and get path variables
with open('config.json','r') as f:
    config = json.load(f) 

dataset_csv_path = os.path.join(config['output_folder_path']) 
model_path = os.path.join(config['output_model_path']) 


################# Function for training the model
def train_model():
    # Load the dataset
    data_path = os.path.join(dataset_csv_path, 'finaldata.csv')
    df = pd.read_csv(data_path)

    # Define features and target variable
    X = df[['lastmonth_activity', 'lastyear_activity', 'number_of_employees']]
    y = df['exited']

    # Initialize the logistic regression model
    model = LogisticRegression(
        C=1.0,
        class_weight=None,
        dual=False,
        fit_intercept=True,
        intercept_scaling=1,
        l1_ratio=None,
        max_iter=100,
        n_jobs=None,
        penalty='l2',
        random_state=0,
        solver='liblinear',
        tol=0.0001,
        verbose=0,
        warm_start=False
    )

    # Train the model
    model.fit(X, y)

    # Ensure the model output directory exists
    os.makedirs(model_path, exist_ok=True)

    # Save the trained model
    model_file_path = os.path.join(model_path, 'trainedmodel.pkl')
    with open(model_file_path, 'wb') as f:
        pickle.dump(model, f)

if __name__ == '__main__':
    train_model()