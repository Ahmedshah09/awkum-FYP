import pandas as pd
import os

# --- Configuration ---
TRAIN_FILE = 'Train.txt'
TEST_FILE = 'Test.txt'
OUTPUT_TRAIN = 'train_cleaned.csv'
OUTPUT_TEST = 'test_cleaned.csv'

# Standard Column Names for NSL-KDD (43 columns total)
# Features 1-41 + Label + Difficulty Score
COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty_level"
]

def clean_and_convert(input_path, output_path):
    print(f"🔄 Processing {input_path}...")
    
    # 1. Check if file exists
    if not os.path.exists(input_path):
        print(f"❌ Error: File '{input_path}' not found.")
        return

    # 2. Load Data (Handle missing headers)
    try:
        # read_csv works for .txt if it's comma-separated
        df = pd.read_csv(input_path, names=COLUMN_NAMES, index_col=False)
    except Exception as e:
        print(f"❌ Error reading file: {e}")
        return

    # 3. Basic Cleaning
    # Drop duplicates if any
    initial_rows = len(df)
    df.drop_duplicates(inplace=True)
    
    # Drop rows with NaN values
    df.dropna(inplace=True)
    
    # (Optional) Drop the 'difficulty_level' column (last one) 
    # It is usually not used for model training, only for evaluating the dataset creators.
    if 'difficulty_level' in df.columns:
        df.drop('difficulty_level', axis=1, inplace=True)

    # 4. Save to CSV
    df.to_csv(output_path, index=False)
    
    print(f"✅ Success! Saved to {output_path}")
    print(f"   - Rows: {len(df)} (Removed {initial_rows - len(df)} duplicates/errors)")
    print(f"   - Columns: {len(df.columns)}")
    print(f"   - Labels found: {df['label'].unique()[:5]}...") # Show sample labels

# --- Run the Logic ---
if __name__ == "__main__":
    clean_and_convert(TRAIN_FILE, OUTPUT_TRAIN)
    clean_and_convert(TEST_FILE, OUTPUT_TEST)