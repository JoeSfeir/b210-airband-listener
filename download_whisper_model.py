"""Download the Whisper model once, in a visible window, retrying until it is complete.
An interrupted download resumes where it stopped.   python download_whisper_model.py [small]"""
import sys
import time
import json
import os

name = sys.argv[1] if len(sys.argv) > 1 else None
if name is None:
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json"), encoding="utf-8") as f:
            name = json.load(f).get("stt_model", "small")
    except Exception:
        name = "small"
from faster_whisper.utils import download_model

for attempt in range(1, 21):
    try:
        print(f"Downloading Whisper '{name}' (attempt {attempt}) ...", flush=True)
        path = download_model(name)
        print("\nDone. Model is in:", path)
        print("You can now start the Airband Listener.")
        break
    except Exception as ex:
        print(f"\nInterrupted: {str(ex)[:160]}\nRetrying in 15 s (the download resumes)...", flush=True)
        time.sleep(15)
else:
    print("\nCould not finish the download. Check the internet connection (a VPN, firewall or antivirus can cut",
          "\nlong downloads from huggingface.co) and run this again.")
