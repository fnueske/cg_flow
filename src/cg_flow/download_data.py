import json
import os
import urllib.request
import zipfile

RECORD_ID = "24922887"  
DEST_DIR = "."
DATA_DIR = os.path.join(DEST_DIR, "data")
RESULTS_DIR = os.path.join(DEST_DIR, "results")

os.makedirs(DATA_DIR, exist_ok=True)

api_url = f"https://zenodo.org/api/records/{RECORD_ID}"
with urllib.request.urlopen(api_url) as response:
    metadata = json.loads(response.read().decode())

for file_info in metadata["files"]:
    filename = file_info["key"]
    download_url = file_info["links"]["self"]
    dest_path = os.path.join(DEST_DIR, filename)

    print(f"Downloading {filename}...")
    urllib.request.urlretrieve(download_url, dest_path)

    if filename == "data.zip":
        print(f"Extracting {filename} into {DATA_DIR}...")
        with zipfile.ZipFile(dest_path, "r") as zip_ref:
            names = [m.filename for m in zip_ref.infolist() if not m.is_dir()]
            if names and all(name.startswith("data/") for name in names):
                zip_ref.extractall(DEST_DIR)
            else:
                zip_ref.extractall(DATA_DIR)

    elif filename == "results.zip":
        print(f"Extracting {filename}...")
        with zipfile.ZipFile(dest_path, "r") as zip_ref:
            names = [m.filename for m in zip_ref.infolist() if not m.is_dir()]

            if names and all(name.startswith("results/") for name in names):
                zip_ref.extractall(DEST_DIR)
            else:
                os.makedirs(RESULTS_DIR, exist_ok=True)
                zip_ref.extractall(RESULTS_DIR)

    # os.remove(dest_path)

print("Done! Files extracted to ./data/ and ./results/")
