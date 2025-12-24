import pandas as pd
import json
import re
import os
import glob
from datetime import datetime

# --- CONFIGURATION ---
RAW_DATA_DIR = '../data/raw'        # Path to your raw logs
PROCESSED_DATA_DIR = '../data/processed' # Path to save the clean CSV
OUTPUT_FILENAME = 'unified_security_events.csv'

def parse_cowrie_line(line):
    """Parses a single line of Cowrie JSON."""
    try:
        log = json.loads(line)
        return {
            'timestamp': log.get('timestamp'),
            'honeypot': 'cowrie',
            'src_ip': log.get('src_ip', 'unknown'),
            'event_type': log.get('eventid', 'unknown'),
            'raw_message': log.get('message', ''),
            'payload_cmd': log.get('input', '')  # The command typed by the attacker
        }
    except json.JSONDecodeError:
        return None

def parse_dionaea_line(line):
    """Parses a single line of Dionaea Text Log."""
    # Regex: [Date Time] Module Message
    pattern = re.compile(r'\[(\d{8} \d{2}:\d{2}:\d{2})\] (\w+) (.*)')
    match = pattern.match(line)
    if match:
        ts_raw, module, msg = match.groups()
        
        # Try to fix timestamp format
        try:
            dt_obj = datetime.strptime(ts_raw, "%d%m%Y %H:%M:%S")
            ts_iso = dt_obj.isoformat()
        except:
            ts_iso = ts_raw

        # Extract IP if present in the message
        ip_search = re.search(r'(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})', msg)
        ip = ip_search.group(1) if ip_search else 'unknown'

        return {
            'timestamp': ts_iso,
            'honeypot': 'dionaea',
            'src_ip': ip,
            'event_type': f"dionaea.{module}",
            'raw_message': msg,
            'payload_cmd': '' # Dionaea captures binaries, rarely commands
        }
    return None

def process_files():
    all_data = []
    
    # 1. Get all files in raw directory
    files = glob.glob(os.path.join(RAW_DATA_DIR, '*'))
    print(f"📂 Found {len(files)} files in {RAW_DATA_DIR}...")

    for filepath in files:
        filename = os.path.basename(filepath)
        print(f"   -> Processing {filename}...", end=" ")
        
        current_file_data = []
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                entry = None
                # Auto-detect format based on content
                if line.strip().startswith('{'):
                    entry = parse_cowrie_line(line)
                elif line.strip().startswith('['):
                    entry = parse_dionaea_line(line)
                
                if entry:
                    current_file_data.append(entry)
        
        print(f"extracted {len(current_file_data)} events.")
        all_data.extend(current_file_data)

    # 2. Convert to DataFrame
    df = pd.DataFrame(all_data)
    
    if df.empty:
        print("❌ Error: No valid data found. Check your log files.")
        return

    # 3. Auto-Label TTPs (The Logic Layer)
    print("🏷️  Applying MITRE ATT&CK labels...")
    def label_ttps(row):
        msg = str(row.get('raw_message', '')).lower()
        cmd = str(row.get('payload_cmd', '')).lower()
        event = str(row.get('event_type', '')).lower()

        if 'login' in event and 'failed' in event: return 'Brute Force'
        if 'curl' in cmd or 'wget' in cmd: return 'Ingress Tool Transfer'
        if 'smb' in event: return 'Exploitation (SMB)'
        if any(x in cmd for x in ['uname', 'whoami', 'id']): return 'Discovery'
        if 'rm ' in cmd or 'chmod' in cmd: return 'Defense Evasion'
        return 'Other'

    df['ttp_label'] = df.apply(label_ttps, axis=1)

    # 4. Save
    if not os.path.exists(PROCESSED_DATA_DIR):
        os.makedirs(PROCESSED_DATA_DIR)
        
    output_path = os.path.join(PROCESSED_DATA_DIR, OUTPUT_FILENAME)
    df.to_csv(output_path, index=False)
    print(f"✅ Success! Saved {len(df)} rows to: {output_path}")

if __name__ == "__main__":
    process_files()