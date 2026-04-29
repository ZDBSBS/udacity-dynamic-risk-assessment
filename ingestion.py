import pandas as pd
import numpy as np
import os
import json
from datetime import datetime




#############Load config.json and get input and output paths
with open('config.json','r') as f:
    config = json.load(f) 

input_folder_path = config['input_folder_path']
output_folder_path = config['output_folder_path']



#############Function for data ingestion
def merge_multiple_dataframe():
    #check for datasets, compile them together, and write to an output file
    
    # 1. List all files in the input folder
    files = os.listdir(input_folder_path)

    # 2. Filter only CSV files
    csv_files = [f for f in files if f.endswith('.csv')]

    # 3. Read all CSV files into pandas DataFrames
    dataframes = []
    for file in csv_files:
        file_path = os.path.join(input_folder_path, file)
        df = pd.read_csv(file_path)
        dataframes.append(df)

    # 4. Concatenate all DataFrames into a single DataFrame
    if len(dataframes) == 0:
        return

    merged_df = pd.concat(dataframes, ignore_index=True)

    # 5. Remove duplicate rows
    merged_df.drop_duplicates(inplace=True)

    # 6. Ensure the output directory exists
    os.makedirs(output_folder_path, exist_ok=True)

    # 7. Save the final merged dataset
    final_data_path = os.path.join(output_folder_path, 'finaldata.csv')
    merged_df.to_csv(final_data_path, index=False)

    # 8. Save a record of ingested files
    ingested_files_path = os.path.join(output_folder_path, 'ingestedfiles.txt')
    with open(ingested_files_path, 'w') as f:
        for file in csv_files:
            f.write(f"{file}\n")


if __name__ == '__main__':
    merge_multiple_dataframe()
