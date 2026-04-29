import pickle
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
from sklearn import metrics
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os

# Import prediction function from diagnostics
from diagnostics import model_predictions


###############Load config.json and get path variables
with open('config.json','r') as f:
    config = json.load(f)

dataset_csv_path = os.path.join(config['output_folder_path'])
test_data_path = os.path.join(config['test_data_path'])
output_model_path = os.path.join(config['output_model_path'])


##############Function for reporting
def score_model():
    # calculate a confusion matrix using the test data and the deployed model
    # write the confusion matrix to the workspace

    # Load test dataset
    test_data_file = os.path.join(test_data_path, 'testdata.csv')
    test_df = pd.read_csv(test_data_file)

    # Get true labels
    y_true = test_df['exited']

    # Get predictions using deployed model
    y_pred = model_predictions()

    # Calculate confusion matrix
    cm = metrics.confusion_matrix(y_true, y_pred)

    # Plot confusion matrix
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')

    # Ensure output directory exists
    os.makedirs(output_model_path, exist_ok=True)

    # Save confusion matrix plot
    output_path = os.path.join(output_model_path, 'confusionmatrix.png')
    plt.savefig(output_path)
    plt.close()


if __name__ == '__main__':
    score_model()