


from pathlib import Path
import numpy as np
import pandas as pd
import json
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU memory:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), "GB")

print("\nChecking input files:")

required_files = [
    "target_bundle.npz",
    "tabular_features.npz",
    "narrative_tokens.npz",
    "nb02_metadata.json",
    "nb03_metadata.json",
    "hazard_vocabulary.csv",
    "severity_vocabulary.csv"
]

for filename in required_files:
    matches = list(Path("/kaggle/input").rglob(filename))
    if matches:
        print(f"FOUND: {filename} -> {matches[0]}")
    else:
        print(f"MISSING: {filename}")


tabular = np.load(tabular_path, allow_pickle=True)

print("TABULAR FEATURES")
for key in tabular.files:
    arr = tabular[key]
    print(key, arr.shape, arr.dtype)

print("\nNARRATIVE TOKENS")
for key in narratives.files:
    arr = narratives[key]
    print(key, arr.shape, arr.dtype)


target_ids = targets["ev_id"].astype(str)
target_splits = targets["split"].astype(str)

narrative_ids = narratives["ev_id"].astype(str)
narrative_splits = narratives["split"].astype(str)

train_ids = tabular["train_ids"].astype(str)
val_ids = tabular["val_ids"].astype(str)
test_ids = tabular["test_ids"].astype(str)

assert len(np.unique(target_ids)) == len(target_ids)
assert len(np.unique(narrative_ids)) == len(narrative_ids)

assert set(train_ids) == set(target_ids[target_splits == "train"])
assert set(val_ids) == set(target_ids[target_splits == "validation"])
assert set(test_ids) == set(target_ids[target_splits == "test"])

assert set(narrative_ids) == set(target_ids)
assert np.array_equal(narrative_ids, target_ids)
assert np.array_equal(narrative_splits, target_splits)

assert len(set(train_ids) & set(val_ids)) == 0
assert len(set(train_ids) & set(test_ids)) == 0
assert len(set(val_ids) & set(test_ids)) == 0

print("ALIGNMENT CHECK PASSED")

print("\nSplit sizes:")
print("Train:", len(train_ids))
print("Validation:", len(val_ids))
print("Test:", len(test_ids))

print("\nNarratives available:", int(narratives["narrative_mask"].sum()))
print("Narratives missing:", int((narratives["narrative_mask"] == 0).sum()))

print("\nSeverity labels:", np.unique(targets["severity_y"], return_counts=True))
print("Severity supervised:", int(targets["severity_mask"].sum()))

print("\nHazard matrix:", targets["hazard_y"].shape)
print("Hazard supervised:", int(targets["hazard_mask"].sum()))

print("\nAll accident IDs, labels, modalities and splits are aligned.")


target_lookup = {ev_id: i for i, ev_id in enumerate(target_ids)}
narrative_lookup = {ev_id: i for i, ev_id in enumerate(narrative_ids)}

split_data = {}

for split_name, ids in [
    ("train", train_ids),
    ("validation", val_ids),
    ("test", test_ids)
]:
    target_idx = np.array([target_lookup[x] for x in ids])
    narrative_idx = np.array([narrative_lookup[x] for x in ids])

    split_data[split_name] = {
        "ev_id": ids,
        "X_num": tabular[f"X_num_{'val' if split_name == 'validation' else split_name}"].astype(np.float32),
        "X_cat": tabular[f"X_cat_{'val' if split_name == 'validation' else split_name}"].astype(np.int64),
        "input_ids": narratives["input_ids"][narrative_idx].astype(np.int64),
        "attention_mask": narratives["attention_mask"][narrative_idx].astype(np.int64),
        "narrative_mask": narratives["narrative_mask"][narrative_idx].astype(np.float32),
        "severity_y": targets["severity_y"][target_idx].astype(np.int64),
        "severity_mask": targets["severity_mask"][target_idx].astype(np.float32),
        "hazard_y": targets["hazard_y"][target_idx].astype(np.float32),
        "hazard_mask": targets["hazard_mask"][target_idx].astype(np.float32)
    }

    assert len(split_data[split_name]["ev_id"]) == len(ids)
    assert split_data[split_name]["X_num"].shape[1] == 27
    assert split_data[split_name]["X_cat"].shape[1] == 15
    assert split_data[split_name]["input_ids"].shape[1] == 256
    assert split_data[split_name]["hazard_y"].shape[1] == 26

    print(
        split_name,
        "| Events:", len(ids),
        "| Numerical:", split_data[split_name]["X_num"].shape,
        "| Categorical:", split_data[split_name]["X_cat"].shape,
        "| Narratives:", int(split_data[split_name]["narrative_mask"].sum())
    )

print("\nALL THREE DATASETS PREPARED SUCCESSFULLY")
