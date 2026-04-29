import pandas as pd
import numpy as np
import time
import os
import json
import pickle
import subprocess

################## Load config.json and get environment variables
with open('config.json','r') as f:
    config = json.load(f)

dataset_csv_path = os.path.join(config['output_folder_path'])
test_data_path = os.path.join(config['test_data_path'])
prod_deployment_path = os.path.join(config['prod_deployment_path'])


################## Function to get model predictions
def model_predictions(filepath=None, df=None):
    # Load deployed model
    model_path = os.path.join(prod_deployment_path, 'trainedmodel.pkl')
    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    # Load data
    if df is None:
        if not filepath:
            raise ValueError("No input data provided for prediction.")
        df = pd.read_csv(filepath)

    # Select features
    X = df[['lastmonth_activity', 'lastyear_activity', 'number_of_employees']]

    # Predict and return list
    preds = model.predict(X)
    return preds.tolist()


################## Function to get summary statistics
def dataframe_summary():
    data_file = os.path.join(dataset_csv_path, 'finaldata.csv')
    df = pd.read_csv(data_file)

    numeric_df = df.select_dtypes(include=[np.number])

    means = numeric_df.mean().tolist()
    medians = numeric_df.median().tolist()
    stds = numeric_df.std().tolist()

    return means + medians + stds


################## Function to check missing data
def missing_data():
    data_file = os.path.join(dataset_csv_path, 'finaldata.csv')
    df = pd.read_csv(data_file)

    missing_percentages = (df.isna().mean() * 100).tolist()
    return missing_percentages


################## Function to get timings
def execution_time():
    start = time.time()
    subprocess.run(['python', 'ingestion.py'], stdout=subprocess.DEVNULL)
    ingestion_time = time.time() - start

    start = time.time()
    subprocess.run(['python', 'training.py'], stdout=subprocess.DEVNULL)
    training_time = time.time() - start

    return [ingestion_time, training_time]


################## Function to check dependencies
def outdated_packages_list():
    result = subprocess.run(
        ["pip", "list", "--outdated", "--format=json"],
        capture_output=True,
        text=True,
        check=True
    )
    packages = json.loads(result.stdout)
    return [
        {
            "package": p["name"],
            "current_version": p["version"],
            "latest_version": p["latest_version"]
        }
        for p in packages
    ]
