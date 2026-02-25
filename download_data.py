import requests
import os

def download_file_from_google_drive(id, destination):
    URL = "https://docs.google.com/uc?export=download"
    session = requests.Session()
    response = session.get(URL, params={'id': id, 'confirm': 't'}, stream=True)
    
    # Check for large file warning/confirmation
    token = None
    for key, value in response.cookies.items():
        if key.startswith('download_warning'):
            token = value
            break
            
    if token:
        params = {'id': id, 'confirm': token}
        response = session.get(URL, params=params, stream=True)
    
    save_response_content(response, destination)

def save_response_content(response, destination):
    CHUNK_SIZE = 32768
    with open(destination, "wb") as f:
        for chunk in response.iter_content(CHUNK_SIZE):
            if chunk: # filter out keep-alive new chunks
                f.write(chunk)

if __name__ == "__main__":
    # Dataset 1: Bitcoin Market Sentiment
    file_id_1 = "1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf"
    destination_1 = "fear_greed_index.csv"
    print(f"Downloading {destination_1}...")
    download_file_from_google_drive(file_id_1, destination_1)
    print("Done.")

    # Dataset 2: Historical Trader Data
    file_id_2 = "1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs"
    destination_2 = "historical_data.csv"
    print(f"Downloading {destination_2}...")
    download_file_from_google_drive(file_id_2, destination_2)
    print("Done.")
