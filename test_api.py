import requests
import os

url = "http://localhost:8000/predict/"
file_path = r"c:\Users\admin\Downloads\speech-emotion-website\backend\data\Ravdess\audio_speech_actors_01-24\Actor_01\03-01-05-01-01-01-01.wav"

if os.path.exists(file_path):
    with open(file_path, "rb") as f:
        files = {"file": (os.path.basename(file_path), f, "audio/wav")}
        response = requests.post(url, files=files)
        print(f"Status Code: {response.status_code}")
        print(f"Response Body: {response.text}")
else:
    print(f"File not found: {file_path}")
