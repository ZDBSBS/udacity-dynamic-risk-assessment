import requests
import json
import os

###################### Specify a URL that resolves to your workspace
URL = "http://127.0.0.1:8000"


###################### Load config.json to get output path
with open('config.json','r') as f:
    config = json.load(f)

output_model_path = os.path.join(config['output_model_path'])


###################### Call each API endpoint and store the responses

# Prediction endpoint (use test data)
response1 = requests.post(
    f"{URL}/prediction",
    json={"filepath": "testdata/testdata.csv"}
)

# Scoring endpoint
response2 = requests.get(f"{URL}/scoring")

# Summary statistics endpoint
response3 = requests.get(f"{URL}/summarystats")

# Diagnostics endpoint
response4 = requests.get(f"{URL}/diagnostics")


###################### Combine all API responses
responses = {
    "prediction": response1.json(),
    "scoring": response2.json(),
    "summary_statistics": response3.json(),
    "diagnostics": response4.json()
}


###################### Write the responses to your workspace
os.makedirs(output_model_path, exist_ok=True)

output_file = os.path.join(output_model_path, "apireturns.txt")
with open(output_file, "w") as f:
    f.write(json.dumps(responses, indent=4))