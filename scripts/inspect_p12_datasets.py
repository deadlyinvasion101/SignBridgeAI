"""SignBridge AI — P12: Online Dataset Endpoint Inspection Script.

Queries and verifies the actual download endpoints, metadata, sizes, and file structures
for candidate ISL datasets:
1. Mendeley Data ISL-CSLTR (kcmpdxky7p)
2. Mendeley Data ISLVT (98mzk82wbb)
3. Hugging Face GloSL ISL (pedroodb/glosl-isl)
4. RKMVERI FDMSE portal (cs.rkmvu.ac.in/~isl/)
5. IIITB Cognitive portal (cognitive.iiitb.ac.in/isli/)
"""

import json
import urllib.request
import urllib.error

headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}

def check_mendeley(dataset_id):
    url = f"https://data.mendeley.com/api/datasets/{dataset_id}"
    print(f"\n--- Checking Mendeley API: {dataset_id} ---")
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            print("Status: Available (HTTP 200)")
            print(f"Title: {data.get('name')}")
            print(f"Version: {data.get('version')}")
            lic = data.get('licence', {})
            print(f"License: {lic.get('name')} ({lic.get('url')})")
            files = data.get('files', [])
            print(f"Total Files: {len(files)}")
            total_size_bytes = sum(f.get('size', 0) for f in files)
            print(f"Total Size: {total_size_bytes / (1024*1024):.2f} MB ({total_size_bytes / (1024*1024*1024):.2f} GB)")
            print("Sample Files:")
            for f in files[:8]:
                print(f"  - {f.get('filename')} ({f.get('size', 0)/(1024*1024):.2f} MB) -> {f.get('content_details', {}).get('download_url')}")
            return {
                "id": dataset_id,
                "status": "Accessible",
                "title": data.get('name'),
                "version": data.get('version'),
                "license": lic.get('name'),
                "file_count": len(files),
                "total_size_mb": total_size_bytes / (1024*1024),
                "sample_files": [f.get('filename') for f in files[:10]]
            }
    except Exception as e:
        print(f"Error fetching {dataset_id}: {e}")
        return {"id": dataset_id, "status": "Error", "error": str(e)}

def check_huggingface(repo_id):
    url = f"https://huggingface.co/api/datasets/{repo_id}"
    print(f"\n--- Checking Hugging Face API: {repo_id} ---")
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            print("Status: Available (HTTP 200)")
            print(f"Repo ID: {data.get('id')}")
            print(f"Author: {data.get('author')}")
            print(f"Last Modified: {data.get('lastModified')}")
            print(f"Private: {data.get('private')}")
            print(f"Tags: {data.get('tags', [])[:6]}")
            return {
                "id": repo_id,
                "status": "Accessible",
                "author": data.get('author'),
                "last_modified": data.get('lastModified'),
                "tags": data.get('tags', [])
            }
    except Exception as e:
        print(f"Error fetching {repo_id}: {e}")
        return {"id": repo_id, "status": "Error", "error": str(e)}

def check_web_endpoint(name, url):
    print(f"\n--- Checking Web Endpoint: {name} ({url}) ---")
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            code = resp.getcode()
            print(f"Status: HTTP {code}")
            return {"name": name, "url": url, "http_status": code, "status": "Online"}
    except urllib.error.HTTPError as e:
        print(f"HTTP Error: {e.code} - {e.reason}")
        return {"name": name, "url": url, "http_status": e.code, "status": f"HTTP {e.code}"}
    except Exception as e:
        print(f"Network/Connection error: {e}")
        return {"name": name, "url": url, "error": str(e), "status": "Connection Error"}

def check_mendeley_html(dataset_slug):
    url = f"https://data.mendeley.com/datasets/{dataset_slug}"
    print(f"\n--- Checking Mendeley HTML: {dataset_slug} ---")
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            html = resp.read().decode('utf-8', errors='ignore')
            title = re.search(r'<title>(.*?)</title>', html)
            print("Title:", title.group(1) if title else "N/A")
            downloads = re.findall(r'https://data\.mendeley\.com/public-files/datasets/[a-zA-Z0-9_\-\.\/]+', html)
            unique_dl = list(dict.fromkeys(downloads))
            print(f"Direct download links found: {len(unique_dl)}")
            for d in unique_dl[:5]:
                print("  Download URL:", d)
            return {"slug": dataset_slug, "title": title.group(1) if title else None, "downloads": unique_dl}
    except Exception as e:
        print(f"Error fetching Mendeley HTML for {dataset_slug}: {e}")
        return {"slug": dataset_slug, "error": str(e)}

if __name__ == '__main__':
    import re
    results = {}
    results['isl_csltr'] = check_mendeley('kcmpdxky7p')
    results['isl_csltr_html'] = check_mendeley_html('kcmpdxky7p/1')
    results['islvt'] = check_mendeley('98mzk82wbb')
    results['islvt_html'] = check_mendeley_html('98mzk82wbb/1')
    results['glosl_isl'] = check_huggingface('pedroodb/glosl-isl')
    results['rkmvu_fdmse'] = check_web_endpoint('FDMSE-ISL (RKMVERI)', 'https://cs.rkmvu.ac.in/~isl/dataset.html')
    results['iiitb_isli'] = check_web_endpoint('IIITB ISL Interpreter', 'https://cognitive.iiitb.ac.in/isli/')
    results['nature_ish_news'] = check_web_endpoint('Nature Scientific Reports ISH-NEWS', 'https://www.nature.com/articles/s41598-026-60893-0')

    with open('SignBridgeAI/logs/p12_endpoint_inspection.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print("\nSaved inspection summary to SignBridgeAI/logs/p12_endpoint_inspection.json")
