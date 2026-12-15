"""Prepare a balanced CICIoT2023 working set from the downloaded source files.

Why this step exists: the official merged files (e.g. Merged01.csv, 712,311 rows)
are ~97.7% attack traffic, which makes binary evaluation misleading. This script
builds a documented, reproducible balanced subset:
  * 100,000 benign flows sampled from Benign_Final/BenignTraffic.pcap.csv
    (that file ships without a label column; every row is benign, label added here)
  * 100,000 attack flows sampled from Merged01.csv, proportional to each attack
    label's frequency (all 34 attack labels in that file are represented)
Seed = 42. Sources: CICIoT2023 (Neto et al., Sensors 2023, DOI 10.3390/s23135941),
Hugging Face mirror bencorn/CIC-IoT-2023 of the official CIC release.
Output: data/ciciot2023_balanced_200k.csv
"""
import pandas as pd

SEED, N_BENIGN, N_ATTACK = 42, 100_000, 100_000

benign = pd.read_csv("data/BenignTraffic.csv")
benign["Label"] = "BenignTraffic"
if len(benign) > N_BENIGN:
    benign = benign.sample(N_BENIGN, random_state=SEED)
print(f"Benign rows used: {len(benign)}")

merged = pd.read_csv("data/Merged01.csv")
attacks = merged[merged["Label"].str.upper() != "BENIGN"]
frac = N_ATTACK / len(attacks)
parts = [g.sample(max(1, round(len(g) * frac)), random_state=SEED)
         for _, g in attacks.groupby("Label")]
attack_sample = pd.concat(parts)
print(f"Attack rows used: {len(attack_sample)} across {attack_sample['Label'].nunique()} attack labels")

out = pd.concat([benign, attack_sample]).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
out.to_csv("data/ciciot2023_balanced_200k.csv", index=False)
print(f"Saved data/ciciot2023_balanced_200k.csv  rows={len(out)}  benign_ratio={(out['Label']=='BenignTraffic').mean():.3f}")
print(out["Label"].value_counts().head(12).to_string())
