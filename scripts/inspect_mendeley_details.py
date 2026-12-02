"""Inspect Mendeley dataset page contents, JSON data, and file download links."""

import requests
import re
import json

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
}

for ds, url in [('ISL-CSLTR', 'https://data.mendeley.com/datasets/kcmpdxky7p/1'), 
                ('ISLVT', 'https://data.mendeley.com/datasets/98mzk82wbb/1')]:
    print(f"\n==================== {ds} ====================")
    r = requests.get(url, headers=headers, timeout=15)
    print("Status:", r.status_code)
    
    # Check for window.__INITIAL_STATE__
    match = re.search(r'window\.__INITIAL_STATE__\s*=\s*(\{.*?\});', r.text)
    if match:
        print("Found window.__INITIAL_STATE__")
        try:
            data = json.loads(match.group(1))
            # print top keys
            print("Initial state keys:", list(data.keys()))
            # look for dataset or files
            if 'dataset' in data:
                print("data['dataset'] keys:", list(data['dataset'].keys()))
            # Search recursively for files list
            def find_files(obj):
                if isinstance(obj, dict):
                    if 'files' in obj and isinstance(obj['files'], list):
                        return obj['files']
                    for v in obj.values():
                        res = find_files(v)
                        if res:
                            return res
                return None
            files = find_files(data)
            if files:
                print(f"Total files in state: {len(files)}")
                for f in files[:8]:
                    print("  File:", f.get('filename') or f.get('name'), 
                          "size:", f.get('size'), 
                          "id:", f.get('id'),
                          "url:", f.get('download_url') or f.get('downloadUrl'))
        except Exception as e:
            print("Error parsing INITIAL_STATE:", e)
    else:
        print("No window.__INITIAL_STATE__ found directly. Searching for JSON-LD or Next data.")
        # Search for any script with type application/json
        json_scripts = re.findall(r'<script[^>]*type=[\"\']application/json[\"\'][^>]*>(.*?)</script>', r.text, re.DOTALL)
        print("JSON script tags count:", len(json_scripts))
        for idx, js in enumerate(json_scripts):
            try:
                js_data = json.loads(js)
                print(f"JSON script {idx} keys:", list(js_data.keys()) if isinstance(js_data, dict) else type(js_data))
            except:
                pass

    # Find all script src and API references
    urls = set(re.findall(r'https://[a-zA-Z0-9_\-\.\/]+', r.text))
    api_urls = [u for u in urls if 'mendeley.com' in u or 'api' in u or 'data' in u]
    print(f"API/Data URLs found ({len(api_urls)}):")
    for u in sorted(api_urls)[:15]:
        print("  ", u)

    # Search for dataset ID or files in any text block
    files_mention = re.findall(r'.{0,50}(?:download|kcmpdxky7p|98mzk82wbb|files|archive).{0,50}', r.text, re.IGNORECASE)
    print(f"Text mentions found ({len(files_mention)}):")
    for tm in files_mention[:10]:
        print("   Snippet:", tm.strip())

