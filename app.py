from flask import Flask, jsonify
import json
import os
import subprocess

import diagnostics


###################### Set up variables for use in our script
app = Flask(__name__)
app.secret_key = '1652d576-484a-49fd-913a-6879acfa6ba4'

with open('config.json','r') as f:
    config = json.load(f)

output_model_path = os.path.join(config['output_model_path'])


####################### Prediction Endpoint
@app.route("/prediction", methods=['POST', 'OPTIONS'])
def predict():
    # call the prediction function you created in Step 3
    predictions = diagnostics.model_predictions()
    return jsonify(predictions), 200


####################### Scoring Endpoint
@app.route("/scoring", methods=['GET', 'OPTIONS'])
def scoring():
    # check the score of the deployed model

    # Run scoring script to ensure latest score
    subprocess.run(['python', 'scoring.py'], stdout=subprocess.DEVNULL)

    score_file = os.path.join(output_model_path, 'latestscore.txt')
    with open(score_file, 'r') as f:
        score = f.read()

    return jsonify({'f1_score': score}), 200


####################### Summary Statistics Endpoint
@app.route("/summarystats", methods=['GET', 'OPTIONS'])
def summarystats():
    # check means, medians, and modes for each column
    summary_stats = diagnostics.dataframe_summary()
    return jsonify(summary_stats), 200


####################### Diagnostics Endpoint
@app.route("/diagnostics", methods=['GET', 'OPTIONS'])
def diagnostics_endpoint():
    # check timing and percent NA values

    timings = diagnostics.execution_time()
    missing = diagnostics.missing_data()

    # dependency check prints to console
    diagnostics.outdated_packages_list()

    return jsonify({
        'timing': timings,
        'missing_data': missing
    }), 200


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=8000, debug=True, threaded=True)
