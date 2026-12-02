import hashlib
import json
from pathlib import Path
import requests

R = Path(r"c:\Users\shivam\SignBridgeAI-Workspace\SignBridgeAI")
out = {}

# 1. Check exact path(s) of dataset_source_license_and_policy_register.csv and compute SHA256
reg_paths = [
    R / "datasets/metadata/dataset_source_license_and_policy_register.csv",
    R / "datasets/metadata/p12_12/dataset_source_license_and_policy_register.csv",
]
out["existing_registers"] = {}
for p in reg_paths:
    rel = str(p.relative_to(R))
    if p.exists():
        out["existing_registers"][rel] = {
            "exists": True,
            "size": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
    else:
        out["existing_registers"][rel] = {"exists": False}

# 2. Locate all local card.json, metadata files, mendeley logs, dataset_research.json
found_meta = []
for base in [R / "datasets/metadata", R / "datasets/continuous_isl", R / "logs"]:
    for f in base.rglob("*"):
        if f.is_file() and any(k in f.name.lower() for k in ["card", "research", "report", "health", "mendeley", "isign", "glosl", "license"]):
            found_meta.append(str(f.relative_to(R)))
out["discovered_local_metadata_files"] = sorted(found_meta)

# Check datasets/metadata/isltranslate_isign contents specifically
isign_dir = R / "datasets/metadata/isltranslate_isign"
if isign_dir.exists():
    out["isltranslate_isign_files"] = [
        {"name": f.name, "size": f.stat().st_size}
        for f in sorted(isign_dir.iterdir()) if f.is_file()
    ]
    for f in sorted(isign_dir.iterdir()):
        if f.suffix.lower() in (".json", ".md", ".txt") and f.stat().st_size < 200_000:
            out[f"local_isign_file_{f.name}"] = f.read_text(encoding="utf-8", errors="replace")[:8000]

# Search for any card.json anywhere in SignBridgeAI
cards = list(R.rglob("*card*.json"))
out["card_json_paths"] = [str(c.relative_to(R)) for c in cards]
for c in cards[:5]:
    out[f"card_{c.name}"] = c.read_text(encoding="utf-8", errors="replace")[:8000]

# Check dataset_research.json & dataset_report.json & mendeley jsons
for rel in [
    "datasets/metadata/dataset_research.json",
    "datasets/metadata/dataset_report.json",
    "logs/mendeley_98mzk82wbb_metadata.json",
]:
    p = R / rel
    if p.exists():
        txt = p.read_text(encoding="utf-8", errors="replace")
        if rel.endswith("mendeley_98mzk82wbb_metadata.json"):
            m = json.loads(txt)
            out["islvt_mendeley_license_details"] = {
                "data_licence": m.get("data_licence"),
                "doi": m.get("doi"),
                "name": m.get("name"),
                "contributors": m.get("contributors"),
                "links": m.get("links"),
                "articles": m.get("articles"),
            }
        else:
            out[rel] = json.loads(txt) if p.stat().st_size < 100_000 else txt[:6000]

# 3. Query public upstream APIs / READMEs (read-only metadata only)
up = {}

def fetch_text(url, headers=None, timeout=15):
    try:
        r = requests.get(url, headers=headers or {"User-Agent": "SignBridgeAI-Audit/1.0"}, timeout=timeout)
        return {"status": r.status_code, "url": r.url, "text": r.text[:15000]}
    except Exception as e:
        return {"status": None, "error": str(e)}

# A. Official Exploration-Lab/iSign
up["hf_exploration_lab_isign_api"] = fetch_text("https://huggingface.co/api/datasets/Exploration-Lab/iSign")
up["hf_exploration_lab_isign_readme"] = fetch_text("https://huggingface.co/datasets/Exploration-Lab/iSign/raw/main/README.md")

# B. pedroodb/glosl-isl
up["hf_pedroodb_glosl_api"] = fetch_text("https://huggingface.co/api/datasets/pedroodb/glosl-isl")
up["hf_pedroodb_glosl_readme"] = fetch_text("https://huggingface.co/datasets/pedroodb/glosl-isl/raw/main/README.md")

# C. Exploration-Lab/ISLTranslate GitHub
up["gh_isltranslate_api"] = fetch_text("https://api.github.com/repos/Exploration-Lab/ISLTranslate")
up["gh_isltranslate_readme"] = fetch_text("https://raw.githubusercontent.com/Exploration-Lab/ISLTranslate/main/README.md")
up["gh_isltranslate_license"] = fetch_text("https://raw.githubusercontent.com/Exploration-Lab/ISLTranslate/main/LICENSE")
up["gh_isltranslate_tree"] = fetch_text("https://api.github.com/repos/Exploration-Lab/ISLTranslate/contents/")

# D. kirandevraj/ISL-Fingerspelling README
up["hf_isl_fs_api"] = fetch_text("https://huggingface.co/api/datasets/kirandevraj/ISL-Fingerspelling")
up["hf_isl_fs_readme"] = fetch_text("https://huggingface.co/datasets/kirandevraj/ISL-Fingerspelling/raw/main/README.md")

# E. Mendeley ISL-CSLTR & ISLVT APIs
up["mendeley_csltr_api"] = fetch_text("https://data.mendeley.com/api/datasets/kcmpdxky7p?version=1")
up["mendeley_islvt_api"] = fetch_text("https://data.mendeley.com/api/datasets/98mzk82wbb?version=1")

# F. Zenodo INCLUDE API
up["zenodo_include_api"] = fetch_text("https://zenodo.org/api/records/4010759")

# G. Nature ISH-NEWS article page
up["nature_ish_news"] = fetch_text("https://www.nature.com/articles/s41598-026-60893-0")

out["upstream"] = up
out_path = R / "logs/p12_12_1_governance_audit.json"
out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("Wrote", out_path)
