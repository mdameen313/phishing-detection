"""
Hybrid Phishing Detector
Layer 1: Trusted domains and strong rules (decide immediately)
Layer 2: Random Forest (only for URLs that show warning signs)

URL length on its own is never treated as a warning sign.
"""

import re
import ipaddress
from urllib.parse import urlsplit

import joblib
import pandas as pd
import tldextract

# Matched as exact domain or real subdomain, never as a substring
TRUSTED_DOMAINS = {
    'google.com', 'google.co.in', 'gmail.com', 'youtube.com',
    'microsoft.com', 'microsoftonline.com', 'live.com', 'office.com', 'office365.com',
    'microsoft365.com', 'cloud.microsoft', 'outlook.com', 'bing.com', 'azure.com',
    'facebook.com', 'twitter.com', 'x.com', 'instagram.com', 'linkedin.com', 'reddit.com',
    'github.com', 'tiktok.com', 'snapchat.com', 'pinterest.com', 'whatsapp.com',
    'telegram.org', 'discord.com', 'twitch.tv',
    'amazon.com', 'amazon.in', 'ebay.com', 'flipkart.com', 'walmart.com', 'target.com',
    'shopify.com', 'etsy.com', 'alibaba.com', 'aliexpress.com', 'bestbuy.com',
    'paypal.com', 'bankofamerica.com', 'chase.com', 'wellsfargo.com', 'capitalone.com',
    'citibank.com', 'hsbc.com', 'barclays.com',
    'banestes.com.br', 'banestes.com', 'bradesco.com.br', 'itau.com.br',
    'santander.com.br', 'bb.com.br', 'caixa.gov.br',
    'hdfcbank.com', 'icicibank.com', 'axisbank.com', 'sbi.co.in', 'kotak.com', 'yesbank.in',
    'idfcfirstbank.com', 'aufin.com', 'pnbindia.in', 'canarabank.com', 'indianbank.in',
    'bankofbaroda.in', 'unionbankofindia.co.in',
    'apple.com', 'ibm.com', 'oracle.com', 'salesforce.com', 'adobe.com', 'intel.com',
    'nvidia.com', 'amd.com', 'cisco.com', 'dell.com', 'hp.com',
    'cnn.com', 'bbc.com', 'reuters.com', 'bloomberg.com', 'nytimes.com', 'wsj.com',
    'economictimes.com', 'yahoo.com', 'duckduckgo.com', 'protonmail.com',
    'stackoverflow.com', 'medium.com', 'wikipedia.org', 'netflix.com', 'spotify.com',
}

# Anyone can publish pages here, so the parent domain's trust does not apply
USER_CONTENT_HOSTS = {'sites.google.com', 'docs.google.com', 'forms.office.com'}

SUSPICIOUS_TLDS = {
    'tk', 'ml', 'ga', 'cf', 'gq', 'xyz', 'top', 'club', 'work', 'click', 'link', 'download',
    'review', 'stream', 'loan', 'men', 'party', 'science', 'racing', 'bid', 'win', 'faith',
    'accountant', 'date', 'trade', 'webcam', 'zip', 'mov', 'rest', 'sbs',
}

BRANDS = [
    'paypal', 'amazon', 'apple', 'google', 'microsoft', 'facebook', 'github', 'twitter',
    'instagram', 'linkedin', 'netflix', 'spotify', 'flipkart', 'bankofamerica', 'wellsfargo',
    'capitalone', 'citibank', 'barclays', 'bradesco', 'santander', 'hdfc', 'icici', 'sbi',
    'axis', 'kotak', 'yesbank', 'idfc', 'indianbank', 'bankofbaroda', 'unionbank',
]

SENSITIVE_WORDS = [
    'login', 'verify', 'secure', 'update', 'confirm', 'password', 'account', 'signin',
    'validate', 'authenticate', 'verification', 'security', 'captcha', 'billing',
    'payment', 'activate', 'recover', 'unlock',
]

SHORTENERS = {
    'bit.ly', 'tinyurl.com', 'goo.gl', 'shorturl.at', 'is.gd', 'ow.ly', 'buff.ly',
    'rebrand.ly', 'tiny.cc', 't.co', 'lnkd.in', 'tiny.one', 'shorte.st',
}


def matches_domain(host, domain):
    return host == domain or host.endswith('.' + domain)


def parse_url(url):
    """Return (parts, host). Host is lowercase without 'www.'"""
    if '://' not in url:
        url = 'https://' + url
    parts = urlsplit(url)
    host = (parts.hostname or '').rstrip('.')
    return parts, host[4:] if host.startswith('www.') else host


def is_ip(host):
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def is_trusted(host):
    if any(matches_domain(host, h) for h in USER_CONTENT_HOSTS):
        return False
    return any(matches_domain(host, d) for d in TRUSTED_DOMAINS)


def brand_in_host(host):
    tokens = re.split(r'[.-]', host.replace('0', 'o').replace('1', 'l'))
    return any(t.startswith(b) or (len(b) >= 6 and b in t) for b in BRANDS for t in tokens)


class HybridPhishingDetector:
    def __init__(self, model_dir='models/'):
        self.rf_model = joblib.load(f'{model_dir}random_forest_final_v3.pkl')
        self.scaler = joblib.load(f'{model_dir}scaler.pkl')
        columns = pd.read_csv('processed_data/train_enhanced.csv', nrows=0).columns
        self.feature_cols = [c for c in columns if c != 'label']
        print(f"✅ Models loaded ({len(self.feature_cols)} features)")

    @staticmethod
    def _result(verdict, confidence, layer, details):
        return {
            'verdict': verdict,
            'confidence': float(confidence),
            'layer': layer,
            'explanation': details[0] if details else 'No suspicious patterns',
            'details': details,
        }

    def check_rules(self, parts, host):
        """Return (strong, weak) lists of reasons."""
        strong, weak = [], []
        suffix = host.rsplit('.', 1)[-1]
        registered_trusted = any(matches_domain(host, d) for d in TRUSTED_DOMAINS)
        brand = not registered_trusted and brand_in_host(host)
        sensitive = any(w in host for w in SENSITIVE_WORDS)

        if parts.username:
            strong.append("Text before '@' hides the real destination")
        if is_ip(host):
            strong.append("IP address used instead of a domain name")
        if brand and sensitive:
            strong.append("Brand name and login-style word in an unofficial domain")
        if suffix in SUSPICIOUS_TLDS:
            if brand or sensitive:
                strong.append(f"High-risk ending .{suffix} with a brand or login-style word")
            else:
                weak.append(f"High-risk domain ending .{suffix}")

        if brand and not sensitive:
            weak.append("Brand name in an unofficial domain")
        if sensitive and not brand and not registered_trusted:
            weak.append("Login-style word in the domain name")
        if 'xn--' in host:
            weak.append("Domain uses lookalike-capable international characters")
        if host.count('.') > 3:
            weak.append("Unusually many subdomains")
        if any(matches_domain(host, s) for s in SHORTENERS):
            weak.append("Shortened URL hides the destination")
        if parts.scheme == 'http' and any(w in parts.path.lower() for w in SENSITIVE_WORDS):
            weak.append("Login-style page without HTTPS")

        return strong, weak

    def extract_features(self, url):
        """Same 16 features as training. Query and fragment are ignored."""
        parts, host = parse_url(url)
        clean = (host + parts.path).rstrip('/')
        domain_info = tldextract.extract(host)
        return {
            'url_length': len(clean),
            'domain_length': len(domain_info.domain),
            'subdomain_length': len(domain_info.subdomain),
            'path_length': len(parts.path.rstrip('/')),
            'num_dots': clean.count('.'),
            'num_hyphens': clean.count('-'),
            'num_underscores': clean.count('_'),
            'num_slashes': clean.count('/'),
            'num_digits': sum(c.isdigit() for c in clean),
            'num_special_chars': sum(not c.isalnum() and c not in '/.:-_' for c in clean),
            'num_sensitive_words': sum(w in clean.lower() for w in SENSITIVE_WORDS),
            'has_@': int('@' in clean),
            'has_https': int(parts.scheme == 'https'),
            'has_ip': int(is_ip(host)),
            'has_suspicious_tld': int(host.rsplit('.', 1)[-1] in SUSPICIOUS_TLDS),
            'is_shortened': int(any(matches_domain(host, s) for s in SHORTENERS)),
        }

    def model_probability(self, url):
        df = pd.DataFrame([self.extract_features(url)])[self.feature_cols]
        scaled = pd.DataFrame(self.scaler.transform(df), columns=self.feature_cols)
        return self.rf_model.predict_proba(scaled)[0][1]

    def predict(self, url):
        try:
            parts, host = parse_url(url)
        except ValueError:
            host = ''
        if not host:
            return self._result('suspicious', 0.5, 'Parser', ['Unable to parse URL'])

        if not parts.username and is_trusted(host):
            return self._result('legitimate', 0.99, 'Whitelist', ['Official domain'])

        strong, weak = self.check_rules(parts, host)
        if strong:
            return self._result('phishing', 0.92, 'Rules', strong + weak)

        # No warning signs: the model is not consulted, so long URLs pass
        if not weak:
            return self._result('legitimate', 0.85, 'No_Rules', [])

        prob = self.model_probability(url)
        # The model may block only when at least two warning signs back it up
        if prob >= 0.80 and len(weak) >= 2:
            return self._result('phishing', prob, 'Rules+RandomForest', weak)
        if prob >= 0.45:
            return self._result('suspicious', prob, 'RandomForest', weak)
        return self._result('legitimate', 1 - prob, 'RandomForest', weak)