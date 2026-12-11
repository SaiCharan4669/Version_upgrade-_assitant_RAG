import pathlib
import requests

TAG = '1.5.2'
VERSIONS = ['1.3','1.4','1.5']
URL =  "https://raw.githubusercontent.com/scikit-learn/scikit-learn/{tag}/doc/whats_new/v{v}.rst"

out = pathlib.Path('data/raw/sklearn')
out.mkdir(parents=True,exist_ok=True)

for v in VERSIONS:
    r = requests.get(URL.format(tag=TAG,v=v),timeout=30)
    print("URL:", r.url)
    print("Status:", r.status_code)
    r.raise_for_status()
    (out / f"v{v}.rst").write_text(r.text, encoding="utf-8")
    print(f"v{v}: {len(r.text):,} chars")