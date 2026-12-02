import json
import csv
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter

R = Path(r"c:\Users\shivam\SignBridgeAI-Workspace\SignBridgeAI")
out = {}


def read_xlsx_stdlib(path: Path):
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path, "r") as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("s:si", ns):
                texts = [t.text or "" for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")]
                shared.append("".join(texts))
        wb_root = ET.fromstring(z.read("xl/workbook.xml"))
        sheets = []
        for idx, sh in enumerate(wb_root.findall(".//s:sheet", ns), start=1):
            name = sh.attrib.get("name", f"Sheet{idx}")
            spath = f"xl/worksheets/sheet{idx}.xml"
            if spath not in z.namelist():
                continue
            sroot = ET.fromstring(z.read(spath))
            rows = []
            for row_el in sroot.findall(".//s:sheetData/s:row", ns):
                vals = []
                for c in row_el.findall("s:c", ns):
                    t = c.attrib.get("t", "")
                    v_el = c.find("s:v", ns)
                    val = v_el.text if v_el is not None else ""
                    if t == "s" and val != "":
                        val = shared[int(val)]
                    elif t == "inlineStr":
                        is_el = c.find("s:is", ns)
                        if is_el is not None:
                            val = "".join(x.text or "" for x in is_el.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"))
                    vals.append(val)
                if any(str(x).strip() != "" for x in vals):
                    rows.append(vals)
            sheets.append((name, rows))
    return sheets


# 1. conversational_manifest_p12_8.csv
with open(R / "datasets" / "metadata" / "conversational_manifest_p12_8.csv", encoding="utf-8") as f:
    cm = list(csv.DictReader(f))
out["p12_8_manifest_rows"] = len(cm)
out["p12_8_manifest_cols"] = list(cm[0].keys()) if cm else []
out["p12_8_by_dataset"] = {}
for ds in sorted(set(r.get("dataset", r.get("dataset_source", "")) for r in cm)):
    sub = [r for r in cm if r.get("dataset", r.get("dataset_source", "")) == ds]
    out["p12_8_by_dataset"][ds] = {
        "rows": len(sub),
        "splits": dict(Counter(r.get("split", "") for r in sub)),
        "signers": dict(Counter(r.get("signer_id", "") for r in sub)),
        "unique_sentences": len(set(r.get("sentence_id", r.get("english_text", r.get("sentence", ""))) for r in sub)),
        "ctc_eligible": dict(Counter(r.get("ctc_eligible", "") for r in sub)),
        "views": dict(Counter(r.get("camera_view", "") for r in sub)),
        "mean_frames": round(sum(float(r.get("num_frames", r.get("frame_count", 0) or 0)) for r in sub) / max(1, len(sub)), 2),
    }

gvocab = json.loads((R / "datasets" / "metadata" / "vocabularies" / "conversational_train_gloss_vocab.json").read_text(encoding="utf-8"))
out["train_gloss_vocab_keys"] = list(gvocab.keys()) if isinstance(gvocab, dict) else len(gvocab)
if isinstance(gvocab, dict):
    for k, v in gvocab.items():
        if isinstance(v, (dict, list)):
            out[f"train_gloss_vocab_{k}_len"] = len(v)
        else:
            out[f"train_gloss_vocab_{k}"] = v

# 2. marathi-English_ISLgloss1.xlsx
xlsx_info = {}
for name, rows in read_xlsx_stdlib(R / "datasets" / "metadata" / "marathi-English_ISLgloss1.xlsx"):
    xlsx_info[name] = {
        "non_empty_rows": len(rows),
        "header": rows[0] if rows else [],
        "sample_rows": rows[1:8],
    }
out["islvt_xlsx"] = xlsx_info

# 3. isl_csltr_master_catalog.csv & archive gap audit
with open(R / "datasets" / "metadata" / "isl_csltr_master_catalog.csv", encoding="utf-8") as f:
    cat = list(csv.DictReader(f))
out["isl_csltr_master_catalog_rows"] = len(cat)
out["isl_csltr_master_catalog_cols"] = list(cat[0].keys()) if cat else []
out["isl_csltr_master_catalog_status"] = dict(Counter(r.get("annotation_status", r.get("status", r.get("gloss_available", ""))) for r in cat))

# 4. audit local_isl_csltr + isl_fingerspelling + manifest_5k overlap
a = json.loads((R / "logs" / "p12_11_dataset_feasibility_audit.json").read_text(encoding="utf-8"))
csltr = a.get("local_isl_csltr", {})
out["local_isl_csltr_summary"] = {
    k: csltr.get(k)
    for k in [
        "archive_counts",
        "local_extracted_sent_jpgs",
        "sign_glosses_csv_rows",
        "p12_8_manifest_csltr_rows",
        "csltr_master_catalog_rows",
        "csltr_catalog_total_video_files",
        "csltr_unannotated_sentences",
    ]
}
out["local_isl_csltr_workbooks"] = csltr.get("xlsx_workbooks")

fs_hf = a.get("external_resources", {}).get("isl_fingerspelling", {}).get("huggingface", {})
insp = fs_hf.get("inspected_files", {})
out["isl_fs_inspected_summary"] = {
    k: {kk: vv for kk, vv in v.items() if kk != "sample_rows"}
    for k, v in insp.items()
}

with open(R / "datasets" / "continuous_isl" / "manifest_5k.csv", encoding="utf-8") as f:
    m5k = list(csv.DictReader(f))
local_vids = set(r["video_ref"] for r in m5k if r.get("video_ref"))

for fname, info in insp.items():
    if "overlapping_video_ids" in info:
        ov_ids = set(info["overlapping_video_ids"])
        out[f"local_5k_overlap_with_{fname}"] = {
            "overlap_video_refs": sorted(local_vids & ov_ids),
            "overlap_video_ref_count": len(local_vids & ov_ids),
            "local_5k_segments_in_overlapping_videos": sum(1 for r in m5k if r.get("video_ref") in ov_ids),
        }

out_path = R / "logs" / "p12_11_extra_checks.json"
out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("Wrote", out_path)
