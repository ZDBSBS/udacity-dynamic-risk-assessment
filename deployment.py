from flask import Flask, session, jsonify, request
import pandas as pd
import numpy as np
import pickle
import os
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import json
import shutil


##################Load config.json and correct path variable
with open('config.json','r') as f:
    config = json.load(f) 

dataset_csv_path = os.path.join(config['output_folder_path']) 
prod_deployment_path = os.path.join(config['prod_deployment_path']) 


####################function for deployment
def store_model_into_pickle():
    # copy the latest pickle file, the latestscore.txt value, 
    # and the ingestfiles.txt file into the deployment directory
        
    # Ensure the production deployment directory exists
    os.makedirs(prod_deployment_path, exist_ok=True)

    # Define source file paths
    model_source = os.path.join(config['output_model_path'], 'trainedmodel.pkl')
    score_source = os.path.join(config['output_model_path'], 'latestscore.txt')
    ingested_files_source = os.path.join(dataset_csv_path, 'ingestedfiles.txt')

    # Copy files to the production deployment directory
    shutil.copy(model_source, prod_deployment_path)
    shutil.copy(score_source, prod_deployment_path)
    shutil.copy(ingested_files_source, prod_deployment_path)


if __name__ == '__main__':
    store_model_into_pickle()
