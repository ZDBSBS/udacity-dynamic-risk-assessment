import os
import json
import subprocess
import sys

################## Load config.json
with open("config.json", "r") as f:
    config = json.load(f)

input_folder_path = config["input_folder_path"]
output_model_path = config["output_model_path"]
prod_deployment_path = config["prod_deployment_path"]


################## Check and read new data
# read ingested files from production deployment
ingested_files_path = os.path.join(prod_deployment_path, "ingestedfiles.txt")

if os.path.exists(ingested_files_path):
    with open(ingested_files_path, "r") as f:
        ingested_files = f.read().splitlines()
else:
    ingested_files = []

# check for new data in source folder
current_files = os.listdir(input_folder_path)
new_data = [f for f in current_files if f not in ingested_files]


################## Gate 1: new data must exist
if len(new_data) == 0:
    print("No new data found. Stopping process.")
    sys.exit(0)


################## Ingest, train, and score on new data
print("New data found. Running ingestion, training, and scoring.")
subprocess.run(["python", "ingestion.py"], check=True)
subprocess.run(["python", "training.py"], check=True)
subprocess.run(["python", "scoring.py"], check=True)


################## Read new and old model scores
new_score_path = os.path.join(output_model_path, "latestscore.txt")
old_score_path = os.path.join(prod_deployment_path, "latestscore.txt")

with open(new_score_path, "r") as f:
    new_score = float(f.read())

with open(old_score_path, "r") as f:
    old_score = float(f.read())


################## Gate 2: deploy only if model improves
if new_score > old_score:
    print("Model improvement detected. Deploying new model.")

    subprocess.run(["python", "deployment.py"], check=True)
    subprocess.run(["python", "reporting.py"], check=True)
    subprocess.run(["python", "apicalls.py"], check=True)
else:
    print("No model improvement detected. Skipping deployment.")
    sys.exit(0)


print("Full process completed successfully.")