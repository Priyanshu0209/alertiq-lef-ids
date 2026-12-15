#!/usr/bin/env bash
# Download CICIoT2023 source files (~215 MB total) and run LEF-IDS on real data.
# Run inside the project folder with the venv active:
#   source venv/bin/activate && bash run_ciciot2023.sh
# Run this script ON ITS OWN until it finishes -- do not start the dashboard
# in the same paste, or a Ctrl+C during the download will leave a partial
# file and the dashboard will start before its data exists.
set -e
cd "$(dirname "$0")"
# Auto-activate the project venv so plain `bash run_ciciot2023.sh` works
if [ -z "$VIRTUAL_ENV" ] && [ -f venv/bin/activate ]; then
  source venv/bin/activate
fi
mkdir -p data

# Download with resume: a previous interrupted download (e.g. Ctrl+C at
# 134/140 MB) resumes instead of restarting, and a partial file is never
# mistaken for a complete one -- the old `[ ! -f file ]` check skipped the
# download whenever ANY file existed, even a truncated one.
# Expected sizes are the Hugging Face files as downloaded on 2026-11-12.
download() { # $1 = filename, $2 = expected bytes, $3 = URL
  local file="data/$1" expected="$2" url="$3" size=0
  if [ -f "$file" ]; then size=$(stat -c%s "$file"); fi
  if [ "$size" -eq "$expected" ]; then
    echo "$1 already downloaded ($size bytes) -- skipping."
    return 0
  fi
  if [ "$size" -gt "$expected" ]; then
    echo "$1 is larger than expected ($size > $expected) -- re-downloading."
    rm -f "$file"
  elif [ "$size" -gt 0 ]; then
    echo "$1 is partial ($size / $expected bytes) -- resuming download..."
  else
    echo "Downloading $1 ($expected bytes)..."
  fi
  curl -L --fail -C - "$url" -o "$file"
  size=$(stat -c%s "$file")
  if [ "$size" -ne "$expected" ]; then
    echo "ERROR: $1 downloaded size $size != expected $expected. Re-run this script to resume." >&2
    exit 1
  fi
}

download "Merged01.csv" 147115614 "https://huggingface.co/datasets/bencorn/CIC-IoT-2023/resolve/main/CSV/MERGED_CSV/Merged01.csv"
download "BenignTraffic.csv" 75100977 "https://huggingface.co/datasets/bencorn/CIC-IoT-2023/resolve/main/CSV/CSV/Benign_Final/BenignTraffic.pcap.csv"
echo "Preparing balanced 200k subset..."
python prepare_ciciot2023.py
echo "Running full experiment suite on CICIoT2023 (results -> real_run/)..."
python run_experiments.py --csv data/ciciot2023_balanced_200k.csv --outdir real_run
echo "Done. Open the dashboard and check the 'CICIoT2023 (Real Data)' tab."
