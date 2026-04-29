import os
import json
import subprocess
import sys

################## Load config.json
with open('config.json', 'r') as f:
    config = json.load(f)

input_folder_path = config['input_folder_path']
output_model_path = config['output_model_path']
prod_deployment_path = config['prod_deployment_path']


################## Check and read new data
# first, read ingestedfiles.txt from production deployment
ingested_files_path = os.path.join(prod_deployment_path, 'ingestedfiles.txt')

if os.path.exists(ingested_files_path):
    with open(ingested_files_path, 'r') as f:
        ingested_files = f.read().splitlines()
else:
    ingested_files = []

# second, check whether new data exists in source folder
current_files = os.listdir(input_folder_path)
new_data = [f for f in current_files if f not in ingested_files]


################## Deciding whether to proceed, part 1
if len(new_data) == 0:
    print("No new data found. Stopping process.")
    sys.exit(0)

print("New data found. Running ingestion.")
subprocess.run(['python', 'ingestion.py'], check=True)


################## Paths to model artifacts
trained_model_path = os.path.join(output_model_path, 'trainedmodel.pkl')
old_score_path = os.path.join(prod_deployment_path, 'latestscore.txt')


################## Cold start check
# If no trained model exists, train, score, and deploy
if not os.path.exists(trained_model_path):
    print("No trained model found in output_model_path. Training, scoring, and deploying initial model.")

    subprocess.run(['python', 'training.py'], check=True)
    subprocess.run(['python', 'scoring.py'], check=True)
    subprocess.run(['python', 'deployment.py'], check=True)

else:
    ################## Checking for model drift
    print("Running scoring to check for model drift.")

    subprocess.run(['python', 'scoring.py'], check=True)

    new_score_path = os.path.join(output_model_path, 'latestscore.txt')
    with open(new_score_path, 'r') as f:
        new_score = float(f.read())

    if os.path.exists(old_score_path):
        with open(old_score_path, 'r') as f:
            old_score = float(f.read())
    else:
        old_score = 0.0

    ################## Deciding whether to proceed, part 2
    if new_score < old_score:
        print("Model drift detected. Re-training and re-deploying.")

        subprocess.run(['python', 'training.py'], check=True)
        subprocess.run(['python', 'scoring.py'], check=True)
        subprocess.run(['python', 'deployment.py'], check=True)

    else:
        print("No model drift detected. Stopping process.")
        sys.exit(0)


################## Diagnostics and reporting
print("Running reporting and API calls.")
subprocess.run(['python', 'reporting.py'], check=True)
subprocess.run(['python', 'apicalls.py'], check=True)

print("Full process completed successfully.")