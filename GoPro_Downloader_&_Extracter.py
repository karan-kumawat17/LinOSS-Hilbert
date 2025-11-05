import gdown
import zipfile
import os

# For a single file (use the file ID from the shareable link)
file_id = "15mUz_PYuYBo-437uo4DGxoW4Tw1oCAoC"  # Extract from share link
url = f"https://drive.google.com/uc?id={file_id}"
output_zip = "GoPro.zip"
gdown.download(url, output_zip, quiet=False, fuzzy=True)

# Unzip the downloaded file
with zipfile.ZipFile("GoPro.zip", 'r') as zip_ref:
    zip_ref.extractall("GoPro_dataset")