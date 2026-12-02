"""SignBridge AI — Phase 12.11 Strictly Read-Only Data Feasibility & Resource Audit.

Audits:
  1. Local ISL-CSLTR (.xlsx sheets via pure stdlib zipfile+XML, archive_file_index_zip64.json,
     687 MP4s vs 663 sequences, 18,863 sentence JPGs, 1,036 word-level JPGs).
  2. Local ISLVT (logs/mendeley_98mzk82wbb_metadata.json, logs/p12_8_islvt_mapping_report.json).
  3. Local iSign / GloSL (datasets/continuous_isl/, datasets/metadata/isltranslate_isign/).
  4. External ISH-NEWS (Zenodo 21027046 & public GDrive folder listing — no video scraping).
  5. External FDMSE-ISL (https://cs.rkmvu.ac.in/~isl/isl-dataset/ page & linked files).
  6. External ISL-Fingerspelling (https://kirandevraj.github.io/ISL-Fingerspelling/ & HF repo,
     checking video_ref overlap against iSign annotations.csv).

Strictly read-only w.r.t. all existing checkpoints, features, manifests, and UI.
Outputs under logs/p12_11_* and datasets/metadata/p12_11/.
"""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
META_P12_11_DIR = PROJECT_ROOT / "datasets" / "metadata" / "p12_11"


def read_xlsx_stdlib(xlsx_path: Path) -> dict:
    """Parse all sheets of an .xlsx workbook using Python stdlib zipfile + XML."""
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rel_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    result = {}
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared_strings = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("main:si", ns):
                txt = "".join(t.text or "" for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"))
                shared_strings.append(txt)

        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_xml = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {}
        for rel in rels_xml:
            rid_to_target[rel.attrib["Id"]] = rel.attrib["Target"]

        def col_idx(cell_ref: str) -> int:
            letters = "".join(ch for ch in cell_ref if ch.isalpha())
            idx = 0
            for ch in letters:
                idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
            return idx - 1

        for sheet in wb.findall(".//main:sheet", ns):
            sname = sheet.attrib["name"]
            rid = sheet.attrib[rel_ns]
            target = rid_to_target[rid]
            if not target.startswith("xl/"):
                target = "xl/" + target.lstrip("/")
            sroot = ET.fromstring(zf.read(target))
            rows = []
            for row in sroot.findall(".//main:sheetData/main:row", ns):
                row_vals = {}
                for c in row.findall("main:c", ns):
                    ref = c.attrib.get("r", "")
                    ci = col_idx(ref) if ref else len(row_vals)
                    ctype = c.attrib.get("t", "")
                    v_el = c.find("main:v", ns)
                    is_el = c.find("main:is", ns)
                    val = ""
                    if ctype == "s" and v_el is not None and v_el.text is not None:
                        val = shared_strings[int(v_el.text)]
                    elif ctype == "inlineStr" and is_el is not None:
                        val = "".join(t.text or "" for t in is_el.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"))
                    elif v_el is not None and v_el.text is not None:
                        val = v_el.text
                    row_vals[ci] = val
                if row_vals:
                    max_c = max(row_vals.keys())
                    rows.append([row_vals.get(i, "") for i in range(max_c + 1)])
            result[sname] = rows
    return result


def audit_isl_csltr() -> dict:
    mc = PROJECT_ROOT / "datasets" / "metadata" / "isl_csltr"
    idx_data = json.loads((mc / "archive_file_index_zip64.json").read_text(encoding="utf-8"))
    entries = idx_data.get("entries", idx_data) if isinstance(idx_data, dict) else idx_data

    mp4s = []
    sent_jpgs = []
    word_jpgs = []
    other_files = []
    for e in entries:
        fn = (e.get("filename") or e.get("name") or str(e)) if isinstance(e, dict) else str(e)
        low = fn.lower()
        if low.endswith(".mp4"):
            mp4s.append(fn)
        elif low.endswith((".jpg", ".jpeg", ".png")):
            if "frames_word_level" in low or "word_level" in low or "/word" in low:
                word_jpgs.append(fn)
            else:
                sent_jpgs.append(fn)
        else:
            other_files.append(fn)

    # Parse all 3 Excel workbooks with stdlib
    xlsx_audits = {}
    for xname in ["ISL_CSLRT_Corpus details.xlsx", "ISL_CSLRT_Corpus_frame_details.xlsx", "ISL_CSLRT_Corpus_word_details.xlsx"]:
        sheets = read_xlsx_stdlib(mc / xname)
        s_info = {}
        for sh, rows in sheets.items():
            header = rows[0] if rows else []
            data_rows = rows[1:] if len(rows) > 1 else []
            s_info[sh] = {
                "rows": len(data_rows),
                "header": header,
                "sample_rows": data_rows[:5],
            }
            if "word_details" in xname.lower() and data_rows:
                # Inspect word counts & path patterns
                s_info[sh]["sample_tail"] = data_rows[-3:]
                paths_col = [r for r in data_rows]
                unique_col0 = len({r[0] for r in data_rows if len(r) > 0})
                s_info[sh]["unique_col0"] = unique_col0
        xlsx_audits[xname] = s_info

    # Check word_jpgs folder structure & sentence_jpgs folder structure
    word_folders = Counter("/".join(p.replace("\\", "/").split("/")[:-1]) for p in word_jpgs)
    sent_folders = Counter("/".join(p.replace("\\", "/").split("/")[:-1]) for p in sent_jpgs)
    mp4_parents = Counter("/".join(p.replace("\\", "/").split("/")[:-1]) for p in mp4s)

    # Compare 687 MP4s against 663 sequences in conversational_manifest_p12_8.csv
    man = pd.read_csv(PROJECT_ROOT / "datasets" / "metadata" / "conversational_manifest_p12_8.csv")
    csltr_man = man[man["dataset_source"] == "isl_csltr"]
    man_sample_ids = set(csltr_man["sample_id"].tolist())
    # Check conversational_manifest.csv / isl_csltr_master_catalog.csv for why 687 -> 663
    cat = pd.read_csv(PROJECT_ROOT / "datasets" / "metadata" / "isl_csltr_master_catalog.csv")
    unannotated_rows = cat[cat["annotated"] == False] if "annotated" in cat.columns else pd.DataFrame()

    # Compare sign_glosses.csv (101 sentences) vs frame_details / corpus details
    gloss_df = pd.read_csv(mc / "ISL Corpus sign glosses.csv")

    return {
        "archive_counts": {
            "total_entries": len(entries),
            "mp4_files": len(mp4s),
            "mp4_unique_parent_dirs": len(mp4_parents),
            "mp4_sample_paths": mp4s[:5],
            "sentence_jpgs": len(sent_jpgs),
            "sentence_jpg_dirs": len(sent_folders),
            "sentence_jpg_sample": sent_jpgs[:4],
            "word_jpgs": len(word_jpgs),
            "word_jpg_dirs": len(word_folders),
            "word_jpg_top_folders": word_folders.most_common(12),
            "word_jpg_sample": word_jpgs[:6],
            "other_files": other_files,
        },
        "local_extracted_sent_jpgs": sum(1 for _ in (PROJECT_ROOT / "datasets" / "raw" / "isl_csltr" / "Frames_Sentence_Level").rglob("*") if _.is_file()),
        "sign_glosses_csv_rows": len(gloss_df),
        "p12_8_manifest_csltr_rows": len(csltr_man),
        "csltr_master_catalog_rows": len(cat),
        "csltr_catalog_total_video_files": int(cat["video_count"].sum()) if "video_count" in cat.columns else None,
        "csltr_unannotated_sentences": unannotated_rows[["english_sentence", "video_count", "video_files"]].to_dict("records") if not unannotated_rows.empty else [],
        "xlsx_workbooks": xlsx_audits,
    }


def audit_islvt() -> dict:
    mendeley = json.loads((LOGS_DIR / "mendeley_98mzk82wbb_metadata.json").read_text(encoding="utf-8"))
    p12_8_islvt = json.loads((LOGS_DIR / "p12_8_islvt_mapping_report.json").read_text(encoding="utf-8"))
    return {
        "mendeley_title": mendeley.get("name") or mendeley.get("title"),
        "mendeley_id": mendeley.get("id"),
        "mendeley_doi": mendeley.get("doi"),
        "mendeley_license": mendeley.get("license"),
        "mendeley_total_files": len(mendeley.get("files", [])),
        "mendeley_file_extensions": dict(Counter(Path(f["filename"]).suffix.lower() for f in mendeley.get("files", []))),
        "p12_8_summary": p12_8_islvt.get("summary", p12_8_islvt),
    }


def audit_isign() -> dict:
    ann = pd.read_csv(PROJECT_ROOT / "datasets" / "metadata" / "isltranslate_isign" / "annotations.csv", low_memory=False)
    m5 = pd.read_csv(PROJECT_ROOT / "datasets" / "continuous_isl" / "manifest_5k.csv")
    return {
        "annotations_total_rows": len(ann),
        "annotations_splits": ann["split"].value_counts().to_dict(),
        "annotations_unique_video_refs": int(ann["video_ref"].nunique()),
        "annotations_non_null_counts": {c: int(ann[c].notna().sum()) for c in ["text", "gloss", "gloss_type", "signer", "start", "end", "fps"]},
        "local_subset_5k_rows": len(m5),
        "local_subset_5k_unique_video_refs": int(m5["video_ref"].nunique()),
        "local_subset_5k_splits": m5["split"].value_counts().to_dict(),
        "local_subset_5k_non_null_gloss": int(m5["gloss"].notna().sum()),
        "local_subset_5k_non_null_signer": int(m5["signer"].notna().sum()),
        "local_subset_5k_non_null_start_end": [int(m5["start"].notna().sum()), int(m5["end"].notna().sum())],
        "local_subset_5k_video_refs_sample": sorted(m5["video_ref"].unique().tolist())[:15],
        "all_6057_video_refs_set_size": int(ann["video_ref"].nunique()),
    }


def safe_get(url: str):
    try:
        return requests.get(url, timeout=25, headers={"User-Agent": "Mozilla/5.0"})
    except Exception as e:
        return e


def audit_external_resources(isign_video_refs: set) -> dict:
    out = {}

    # 1. ISH-NEWS Zenodo & GDrive
    rz = safe_get("https://zenodo.org/api/records/21027046")
    if isinstance(rz, Exception):
        out["ish_news_zenodo"] = {"error": str(rz)}
    else:
        zd = rz.json() if rz.status_code == 200 else {}
        out["ish_news_zenodo"] = {
            "status_code": rz.status_code,
            "title": zd.get("metadata", {}).get("title"),
            "doi": zd.get("doi"),
            "license": zd.get("metadata", {}).get("license"),
            "creators": [c.get("name") for c in zd.get("metadata", {}).get("creators", [])],
            "files": [{"key": f["key"], "size": f["size"], "link": f["links"]["self"]} for f in zd.get("files", [])],
        }
        # If there's a small zip/py/README on Zenodo (< 5 MB), inspect its filenames/structure
        for f in zd.get("files", []):
            if f["key"].endswith(".zip") and f["size"] < 5_000_000:
                import io
                zr = safe_get(f["links"]["self"])
                if not isinstance(zr, Exception) and zr.status_code == 200:
                    with zipfile.ZipFile(io.BytesIO(zr.content)) as zf:
                        out["ish_news_zenodo"]["zip_members"] = zf.namelist()[:60]
                        for m in zf.namelist():
                            if m.lower().endswith((".md", ".txt", ".py")) and zf.getinfo(m).file_size < 30000:
                                txt = zf.read(m).decode("utf-8", errors="ignore")
                                out["ish_news_zenodo"].setdefault("text_excerpts", {})[m] = txt[:2500]

    rd = safe_get("https://drive.google.com/drive/folders/1cr2CETamR8qrkJQ-eHDreAsTavBXMOj6")
    if isinstance(rd, Exception):
        out["ish_news_gdrive"] = {"error": str(rd)}
    else:
        hits = re.findall(r"([A-Za-z0-9_.\- ]+\.(?:csv|tsv|json|xlsx|txt|zip|py|md))", rd.text, re.I)
        out["ish_news_gdrive"] = {
            "status_code": rd.status_code,
            "detected_file_names": sorted(set(h.strip() for h in hits if len(h.strip()) < 70))[:50],
        }

    # 2. FDMSE-ISL
    rf = safe_get("https://cs.rkmvu.ac.in/~isl/isl-dataset/")
    if isinstance(rf, Exception):
        out["fdmse_isl"] = {"error": str(rf)}
    else:
        txt = re.sub(r"<[^>]+>", " ", rf.text)
        txt = re.sub(r"\s+", " ", txt).strip()
        links = re.findall(r'href=["\']([^"\']+)["\']', rf.text, re.I)
        emails = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", txt)
        out["fdmse_isl"] = {
            "status_code": rf.status_code,
            "emails": sorted(set(emails)),
            "relevant_links": [l for l in links if not l.startswith("#") and not l.endswith((".css", ".js", ".png", ".jpg"))][:40],
            "text_excerpt": txt[:3500],
        }

    # 3. ISL-Fingerspelling (Webpage + Hugging Face repo)
    rfs = safe_get("https://kirandevraj.github.io/ISL-Fingerspelling/")
    rhf = safe_get("https://huggingface.co/api/datasets/kirandevraj/ISL-Fingerspelling")
    fs_out = {}
    if not isinstance(rfs, Exception):
        txt = re.sub(r"<[^>]+>", " ", rfs.text)
        txt = re.sub(r"\s+", " ", txt).strip()
        links = re.findall(r'href=["\']([^"\']+)["\']', rfs.text, re.I)
        fs_out["webpage"] = {
            "status_code": rfs.status_code,
            "links": sorted(set(links))[:40],
            "text_excerpt": txt[:3000],
        }
    if not isinstance(rhf, Exception) and rhf.status_code == 200:
        hd = rhf.json()
        sibs = [s["rfilename"] for s in hd.get("siblings", [])]
        fs_out["huggingface"] = {
            "status_code": rhf.status_code,
            "cardData": hd.get("cardData"),
            "files": sibs,
        }
        # Inspect small annotation CSVs/JSONs on HF if < 5 MB to check overlap with iSign video_refs!
        for fn in sibs:
            if fn.endswith((".csv", ".json", ".txt", ".md")) and "readme" not in fn.lower():
                raw_url = f"https://huggingface.co/datasets/kirandevraj/ISL-Fingerspelling/resolve/main/{fn}"
                rf_file = safe_get(raw_url)
                if not isinstance(rf_file, Exception) and rf_file.status_code == 200:
                    content = rf_file.text
                    fs_out["huggingface"].setdefault("inspected_files", {})[fn] = {
                        "bytes": len(rf_file.content),
                        "head_lines": content.splitlines()[:8],
                    }
                    if fn.endswith(".csv"):
                        import io
                        fdf = pd.read_csv(io.StringIO(content))
                        vid_cols = [c for c in fdf.columns if "vid" in c.lower() or "url" in c.lower() or "id" in c.lower()]
                        overlap = 0
                        for vc in vid_cols:
                            vals = set(fdf[vc].astype(str).tolist())
                            overlap = max(overlap, len(vals & isign_video_refs))
                        fs_out["huggingface"]["inspected_files"][fn]["rows"] = len(fdf)
                        fs_out["huggingface"]["inspected_files"][fn]["cols"] = list(fdf.columns)
                        fs_out["huggingface"]["inspected_files"][fn]["isign_video_ref_overlap"] = overlap
                        if "split" in fdf.columns:
                            fs_out["huggingface"]["inspected_files"][fn]["split_counts"] = fdf["split"].value_counts().to_dict()
                        if "signer" in fdf.columns:
                            fs_out["huggingface"]["inspected_files"][fn]["signer_counts"] = fdf["signer"].value_counts().to_dict()
    out["isl_fingerspelling"] = fs_out
    return out


def main():
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    META_P12_11_DIR.mkdir(parents=True, exist_ok=True)

    csltr = audit_isl_csltr()
    islvt = audit_islvt()
    isign = audit_isign()

    ann = pd.read_csv(PROJECT_ROOT / "datasets" / "metadata" / "isltranslate_isign" / "annotations.csv", low_memory=False)
    isign_refs = set(ann["video_ref"].dropna().astype(str).unique().tolist())
    ext = audit_external_resources(isign_refs)

    payload = {
        "local_isl_csltr": csltr,
        "local_islvt": islvt,
        "local_isign": isign,
        "external_resources": ext,
    }
    out_path = LOGS_DIR / "p12_11_dataset_feasibility_audit.json"
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print("Saved P12.11 dataset feasibility audit ->", out_path)

    print("\n=== ISL-CSLTR SUMMARY ===")
    print("Archive counts:", {k: v for k, v in csltr["archive_counts"].items() if k != "word_jpg_top_folders" and "sample" not in k})
    print("Word JPG top folders:", csltr["archive_counts"]["word_jpg_top_folders"][:6])
    print("Unannotated sentences:", csltr["csltr_unannotated_sentences"])
    for xk, xv in csltr["xlsx_workbooks"].items():
        print("XLSX:", xk, {sk: (sv["rows"], sv["header"]) for sk, sv in xv.items()})

    print("\n=== ISLVT SUMMARY ===")
    print(islvt["mendeley_title"], "total files:", islvt["mendeley_total_files"], "ext:", islvt["mendeley_file_extensions"])

    print("\n=== ISH-NEWS / FDMSE / ISL-FS SUMMARY ===")
    print("ISH-NEWS Zenodo:", {k: v for k, v in ext.get("ish_news_zenodo", {}).items() if k != "text_excerpts"})
    print("ISH-NEWS GDrive:", ext.get("ish_news_gdrive"))
    print("FDMSE emails/links:", ext.get("fdmse_isl", {}).get("emails"), ext.get("fdmse_isl", {}).get("relevant_links"))
    print("ISL-FS HF:", ext.get("isl_fingerspelling", {}).get("huggingface"))


if __name__ == "__main__":
    main()
