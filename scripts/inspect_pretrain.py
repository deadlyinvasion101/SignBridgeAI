import csv
from pathlib import Path
from collections import Counter, defaultdict

base = Path(__file__).resolve().parent.parent
manifest_path = base / "datasets" / "metadata" / "manifest_alphabet_features.csv"

with open(manifest_path, "r", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if r["extraction_status"] != "MISSING_RAW_FILE"]

print(f"Total active rows: {len(rows)}")
by_split = Counter(r["dataset_split"] for r in rows)
print("By split:", dict(by_split))

by_modality = Counter(r["modality"] for r in rows)
print("By modality:", dict(by_modality))

by_signer = Counter(r["signer_id"] for r in rows)
print("By signer:", dict(by_signer))

# Check datasets
by_ds = Counter(r["original_dataset"] for r in rows)
print("By dataset:", dict(by_ds))

# Static classes by split
static_rows = [r for r in rows if r["modality"] == "static_image"]
print(f"Total static rows: {len(static_rows)}")

classes_in_train = Counter(r["canonical_label"] for r in static_rows if r["dataset_split"] == "train")
classes_in_val = Counter(r["canonical_label"] for r in static_rows if r["dataset_split"] == "validation")
classes_in_test = Counter(r["canonical_label"] for r in static_rows if r["dataset_split"] == "test")

print(f"\nUnique static classes in train: {len(classes_in_train)}")
print("Classes in train:", sorted(classes_in_train.keys()))
print(f"\nUnique static classes in val: {len(classes_in_val)}")
print("Classes in val:", sorted(classes_in_val.keys()))
print(f"\nUnique static classes in test: {len(classes_in_test)}")
print("Classes in test:", sorted(classes_in_test.keys()))

# Check static Z vs dynamic Z
print("\nZ in static rows:", len([r for r in static_rows if r["canonical_label"] == "Z"]))
print("J in static rows:", len([r for r in static_rows if r["canonical_label"] == "J"]))

# Check numerals
num_rows = [r for r in static_rows if r["category"] == "numeral"]
print("Numeral classes present:", sorted(list(set(r["canonical_label"] for r in num_rows))))
for num in sorted(list(set(r["canonical_label"] for r in num_rows))):
    cnts = {sp: sum(1 for r in num_rows if r["canonical_label"] == num and r["dataset_split"] == sp) for sp in ["train", "validation", "test"]}
    print(f"  Numeral '{num}': {cnts}")

dyn_rows = [r for r in rows if r["modality"] == "dynamic_video"]
print(f"\nDynamic rows: {len(dyn_rows)}")
for r in dyn_rows:
    print(f"  {r['canonical_label']} - {r['signer_id']} ({r['dataset_split']}) - {r['original_file_path']}")
