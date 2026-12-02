import requests
import json

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'application/json',
}

for ds in ['kcmpdxky7p', '98mzk82wbb']:
    url = f"https://data.mendeley.com/public-api/datasets/{ds}"
    r = requests.get(url, headers=headers, timeout=10)
    print(f"\n==================== {ds} (HTTP {r.status_code}) ====================")
    if r.status_code == 200:
        data = r.json()
        print("Name:", data.get("name"))
        print("Version:", data.get("version"))
        print("DOI:", data.get("doi", {}).get("id"))
        print("License:", data.get("licence", {}).get("name"))
        print("Categories:", data.get("categories"))
        print("Authors:", [a.get("first_name", "") + " " + a.get("last_name", "") for a in data.get("authors", [])])
        files = data.get("files", [])
        print(f"Total Files: {len(files)}")
        total_size = sum(f.get("size", 0) for f in files)
        print(f"Total Size: {total_size / (1024*1024):.2f} MB ({total_size / (1024*1024*1024):.2f} GB)")
        for f in files:
            print(f"  - {f.get('filename')} | Size: {f.get('size', 0)/(1024*1024):.2f} MB | ID: {f.get('id')} | Download: {f.get('content_details', {}).get('download_url')}")
        
        # Save exact metadata to JSON
        with open(f"SignBridgeAI/logs/mendeley_{ds}_metadata.json", "w", encoding="utf-8") as out:
            json.dump(data, out, indent=2)
