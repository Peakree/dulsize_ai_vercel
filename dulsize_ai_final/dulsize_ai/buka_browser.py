"""Menunggu server siap, lalu membuka browser."""
import time, urllib.request, webbrowser

URL = "http://127.0.0.1:5000"
for _ in range(120):
    try:
        urllib.request.urlopen(URL + "/health", timeout=1)
        webbrowser.open(URL)
        break
    except OSError:
        time.sleep(1)
