import pandas as pd
import json
import re
import os
from datetime import datetime

# --- CONFIGURATION ---
# We use dynamic paths to find the files right next to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
COWRIE_FILE = os.path.join(BASE_DIR, 'cowrie (2).json')
DIONAEA_FILE = os.path.join(BASE_DIR, 'dionaea (1).json')
OUTPUT_FILE = os.path.join(BASE_DIR, 'unified_ttp_dataset.csv')

def parse_cowrie():
    print(f"   - Reading Cowrie logs from: {os.path.basename(COWRIE_FILE)}...")
    data = []
    if not os.path.exists(COWRIE_FILE):
        print(f"❌ Error: Could not find {COWRIE_FILE}")
        return []

    with open(COWRIE_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                log = json.loads(line)
                # We only care about commands and logins for TTPs
                if 'input' in log or 'login' in log.get('eventid', ''):
                    entry = {
                        'timestamp': log.get('timestamp'),
                        'source': 'cowrie',
                        'event_type': log.get('eventid'),
                        'payload': log.get('input', ''), # The hacker's command
                        'message': log.get('message', '')
                    }
                    data.append(entry)
            except ValueError:
                continue
    return data

def parse_dionaea():
    print(f"   - Reading Dionaea logs from: {os.path.basename(DIONAEA_FILE)}...")
    data = []
    if not os.path.exists(DIONAEA_FILE):
        print(f"❌ Error: Could not find {DIONAEA_FILE}")
        return []

    # Regex for Dionaea: [Date Time] Module Message
    # Example: [28102025 06:24:22] smbd ...
    pattern = re.compile(r'\[(\d{8} \d{2}:\d{2}:\d{2})\] (\w+) (.*)')

    with open(DIONAEA_FILE, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            match = pattern.match(line)
            if match:
                ts_raw, module, msg = match.groups()
                entry = {
                    'timestamp': ts_raw, # Keep raw for now
                    'source': 'dionaea',
                    'event_type': f"dionaea.{module}",
                    'payload': '', # Dionaea captures binaries, not usually text commands
                    'message': msg
                }
                data.append(entry)
    return data

def label_ttps(row):
    """
    The 'Teacher' Function:
    Maps raw logs to MITRE ATT&CK TTPs so the AI can learn.
    """
    cmd = str(row['payload']).lower()
    msg = str(row['message']).lower()
    evt = str(row['event_type']).lower()

    # --- TTP RULES ---
    
    # 1. T1105 - Ingress Tool Transfer (Downloading Malware)
    if any(x in cmd for x in ['wget', 'curl', 'ftp', 'scp', 'tftp']):
        return 'T1105 - Tool Transfer'
    if 'dionaea.download' in evt or 'download' in msg:
        return 'T1105 - Tool Transfer'

    # 2. T1082 - System Information Discovery (Recon)
    if any(x in cmd for x in ['uname', 'whoami', 'cat /proc', 'lscpu', 'id']):
        return 'T1082 - System Discovery'

    # 3. T1070 - Indicator Removal on Host (Covering Tracks)
    if 'rm ' in cmd or 'history -c' in cmd:
        return 'T1070 - Defense Evasion'

    # 4. T1110 - Brute Force (Login Attempts)
    if 'login' in evt or 'failed' in msg or 'accept' in msg:
        return 'T1110 - Brute Force'

    # 5. T1210 - Exploitation of Remote Services (SMB/WannaCry)
    if 'smbd' in evt or 'smb' in msg:
        return 'T1210 - SMB Exploitation'
        
    # 6. T1059 - Command and Scripting Interpreter (General Shell)
    if 'cowrie.command.input' in evt and row['payload']:
        return 'T1059 - Command Execution'

    return 'Benign/Other' # Noise

# --- MAIN EXECUTION ---
print("🧹 STARTING LOG CLEANER...")

# 1. Parse
cowrie_data = parse_cowrie()
dionaea_data = parse_dionaea()

# 2. Merge
all_data = cowrie_data + dionaea_data
if not all_data:
    print("❌ Error: No data found in files. Check filenames.")
    exit()

df = pd.DataFrame(all_data)
print(f"   - Merged {len(df)} total raw events.")

# 3. Apply TTP Labels
print("🏷️  Applying MITRE TTP Labels...")
df['ttp_label'] = df.apply(label_ttps, axis=1)

# 4. Filter Noise (Optional: Remove 'Benign/Other' to train only on attacks)
# df = df[df['ttp_label'] != 'Benign/Other'] 

# 5. Save
df.to_csv(OUTPUT_FILE, index=False)
print(f"✅ SUCCESS! Clean dataset saved to: {OUTPUT_FILE}")
print("-" * 30)
print(df['ttp_label'].value_counts())