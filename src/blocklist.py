"""
Known-phishing lookup: Google Safe Browsing plus public feeds held in memory.
"""

import hashlib
import os
import threading
import time
from urllib.parse import urlsplit

import requests
from dotenv import load_dotenv

load_dotenv() 
FEEDS = {
    'OpenPhish': 'https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt',
    'Phishing.Database': 'https://phish.co.za/latest/phishing-links-ACTIVE.txt',
}
REFRESH_SECONDS = 6 * 3600
GSB_KEY = os.environ.get('SAFE_BROWSING_API_KEY', '')
GSB_URL = 'https://safebrowsing.googleapis.com/v5/urls:search'


def normalize(url):
    """Same form for feed entries and visited URLs (path stays case-sensitive)."""
    if '://' not in url:
        url = 'http://' + url
    p = urlsplit(url.strip())
    host = (p.hostname or '').rstrip('.')
    if host.startswith('www.'):
        host = host[4:]
    query = '?' + p.query if p.query else ''
    return host + p.path.rstrip('/') + query


def digest(text):
    # 64-bit integers use far less memory than hundreds of thousands of strings
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big')


class Blocklist:
    def __init__(self):
        self.feeds = {}
        threading.Thread(target=self._refresh_forever, daemon=True).start()

    def _load(self, name, url):
        entries = set()
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                try:
                    text = line.decode('utf-8', 'ignore').strip()
                    if text:
                        entries.add(digest(normalize(text)))
                except ValueError:
                    continue  # skip malformed entries
        if entries:
            self.feeds[name] = entries
            print(f"✅ {name}: {len(entries):,} URLs loaded")

    def _refresh_forever(self):
        while True:
            for name, url in FEEDS.items():
                try:
                    self._load(name, url)
                except Exception as e:
                    print(f"⚠️ {name} refresh failed, keeping old copy: {e}")
            time.sleep(REFRESH_SECONDS)

    def _safe_browsing(self, url):
        if not GSB_KEY:
            return False
        try:
            r = requests.get(GSB_URL, params={'urls': url, 'alt': 'json'},
                             headers={'X-Goog-Api-Key': GSB_KEY}, timeout=3)
            r.raise_for_status()
            return any('SOCIAL_ENGINEERING' in t.get('threatTypes', []) or
                       'MALWARE' in t.get('threatTypes', [])
                       for t in r.json().get('threats', []))
        except Exception as e:
            # Print the type only: the message can contain the visited URL
            print(f"⚠️ Safe Browsing lookup failed: {type(e).__name__}")
            return False

    def check(self, url, use_feeds=True):
        """Return the name of the list that has the URL, or None."""
        if use_feeds:
            full = normalize(url)
            keys = {digest(full), digest(full.split('?')[0])}
            for name, entries in list(self.feeds.items()):
                if keys & entries:
                    return name
        if self._safe_browsing(url):
            return 'Google Safe Browsing'
        return None