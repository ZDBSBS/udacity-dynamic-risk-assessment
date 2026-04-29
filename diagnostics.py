import pandas as pd
import numpy as np
import time
import os
import json
import pickle
import subprocess

##################Load config.json and get environment variables
with open('config.json','r') as f:
    config = json.load(f)

dataset_csv_path = os.path.join(config['output_folder_path'])
test_data_path = os.path.join(config['test_data_path'])
prod_deployment_path = os.path.join(config['prod_deployment_path'])


##################Function to get model predictions
def model_predictions():
    # read the deployed model and a test dataset, calculate predictions
    # return value should be a list containing all predictions

    model_file = os.path.join(prod_deployment_path, 'trainedmodel.pkl')
    with open(model_file, 'rb') as f:
        model = pickle.load(f)

    test_data_file = os.path.join(test_data_path, 'testdata.csv')
    test_df = pd.read_csv(test_data_file)

    X_test = test_df[['lastmonth_activity',
                      'lastyear_activity',
                      'number_of_employees']]

    predictions = model.predict(X_test)

    return predictions.tolist()


##################Function to get summary statistics
def dataframe_summary():
    # calculate summary statistics here
    # return value should be a list containing all summary statistics

    data_file = os.path.join(dataset_csv_path, 'finaldata.csv')
    df = pd.read_csv(data_file)

    numeric_df = df.select_dtypes(include=[np.number])

    means = numeric_df.mean().tolist()
    medians = numeric_df.median().tolist()
    stds = numeric_df.std().tolist()

    return means + medians + stds


##################Function to check missing data
def missing_data():
    # calculate the percent of missing values for each column

    data_file = os.path.join(dataset_csv_path, 'finaldata.csv')
    df = pd.read_csv(data_file)

    missing_percentages = (df.isna().mean() * 100).tolist()

    return missing_percentages


##################Function to get timings
def execution_time():
    # calculate timing of training.py and ingestion.py
    # return a list of 2 timing values in seconds

    start = time.time()
    subprocess.run(['python', 'ingestion.py'], stdout=subprocess.DEVNULL)
    ingestion_time = time.time() - start

    start = time.time()
    subprocess.run(['python', 'training.py'], stdout=subprocess.DEVNULL)
    training_time = time.time() - start

    return [ingestion_time, training_time]


##################Function to check dependencies
def outdated_packages_list():
    # get a list of outdated packages

    result = subprocess.run(
        ['pip', 'list', '--outdated'],
        capture_output=True,
        text=True
    )

    print(result.stdout)


if __name__ == '__main__':
    model_predictions()
    dataframe_summary()
    missing_data()
    execution_time()
    outdated_packages_list()