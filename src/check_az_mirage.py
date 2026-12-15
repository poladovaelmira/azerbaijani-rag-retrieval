import os
import pandas as pd

def check_dataset():
    # Define the path to the dataset file
    data_path = "data/az_mirage.csv"
    
    # Check if the dataset file exists
    if not os.path.exists(data_path):
        print(f"Warning: {data_path} not found. Please place the dataset in the 'data/' directory.")
        return

    # Load the dataset using pandas
    df = pd.read_csv(data_path)
    print("Dataset successfully loaded!")
    print(f"Number of rows: {df.shape[0]}, Number of columns: {df.shape[1]}")
    print("Columns:", df.columns.tolist())
    
    # Verify the presence of article_id and chunk_id columns
    if 'article_id' in df.columns and 'chunk_id' in df.columns:
        print("✓ 'article_id' and 'chunk_id' columns are present.")
    else:
        print("⚠ Warning: 'article_id' or 'chunk_id' columns do not match perfectly. Please check column names.")

if __name__ == "__main__":
    check_dataset()
