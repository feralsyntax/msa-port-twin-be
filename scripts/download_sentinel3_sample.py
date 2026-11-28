import os

import requests
from dotenv import load_dotenv

load_dotenv(".env")

username = os.environ["CDSE_USERNAME"]
password = os.environ["CDSE_PASSWORD"]

token_url = (
    "https://identity.dataspace.copernicus.eu/auth/realms/"
    "CDSE/protocol/openid-connect/token"
)

auth = requests.post(
    token_url,
    data={
        "client_id": "cdse-public",
        "grant_type": "password",
        "username": username,
        "password": password,
    },
    timeout=60,
)
auth.raise_for_status()

access_token = auth.json()["access_token"]

product_id = "0e497731-3066-42dd-95ce-5ed9fffde4c9"


nodes_url = (
    f"https://download.dataspace.copernicus.eu/odata/v1/Products({product_id})/Nodes"
)

response = requests.get(
    nodes_url,
    headers={"Authorization": f"Bearer {access_token}"},
    timeout=60,
)

response.raise_for_status()
print(response.json())

output_dir = "data/raw/sentinel3"
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(
    output_dir,
    "S3B_20200926_enhanced_measurement.nc",
)

print("Downloading Sentinel-3 enhanced measurements...")

product_folder = response.json()["result"][0]["Name"]

download_url = (
    f"https://download.dataspace.copernicus.eu/odata/v1/"
    f"Products({product_id})/Nodes({product_folder})/"
    f"Nodes(enhanced_measurement.nc)/$value"
)

nested_nodes_url = (
    f"https://download.dataspace.copernicus.eu/odata/v1/"
    f"Products({product_id})/Nodes({product_folder})/Nodes"
)

response = requests.get(
    nested_nodes_url,
    headers={"Authorization": f"Bearer {access_token}"},
    timeout=60,
)

response.raise_for_status()
print(response.json())

with requests.get(
    download_url,
    headers={"Authorization": f"Bearer {access_token}"},
    stream=True,
    timeout=(60, 300),
) as response:
    response.raise_for_status()

    with open(output_path, "wb") as file:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                file.write(chunk)

print(f"Download complete: {output_path}")
print(f"File size: {os.path.getsize(output_path) / (1024 * 1024):.2f} MB")
