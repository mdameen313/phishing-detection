# threshold_calculator.py
import pandas as pd
import numpy as np

print("Calculating feature thresholds from dataset...\n")

# Load dataset
try:
    df = pd.read_csv('processed_data/train_enhanced.csv')
except FileNotFoundError:
    try:
        df = pd.read_csv('../processed_data/train_enhanced.csv')
    except FileNotFoundError:
        print("❌ Error: Could not find train_enhanced.csv")
        exit()

# Split by label
phishing = df[df['label'] == 1]
legit = df[df['label'] == 0]

features = [
    'path_length', 'url_length', 'domain_length', 
    'num_digits', 'num_dots', 'num_hyphens', 'num_slashes'
]

print(f"{'Feature':<18} | {'Legit Avg':<10} | {'Phishing Avg':<12} | {'Legit 90% Max':<14} | {'Phishing 90% Max':<14}")
print("-" * 75)

for feature in features:
    l_mean = legit[feature].mean()
    p_mean = phishing[feature].mean()
    
    # 90th percentile shows the "upper limit" of normal behavior
    l_90 = legit[feature].quantile(0.90)
    p_90 = phishing[feature].quantile(0.90)
    
    print(f"{feature:<18} | {l_mean:<10.1f} | {p_mean:<12.1f} | {l_90:<14.1f} | {p_90:<14.1f}")

print("\n" + "="*75)
print("BINARY FEATURES (% of URLs that have this feature)")
print("="*75)

binary_features = ['has_@', 'has_ip', 'has_suspicious_tld', 'is_shortened', 'has_https']

for bf in binary_features:
    l_pct = (legit[bf].sum() / len(legit)) * 100
    p_pct = (phishing[bf].sum() / len(phishing)) * 100
    print(f"{bf:<20} | Legit: {l_pct:>5.1f}% | Phishing: {p_pct:>5.1f}%")

print("\n" + "="*75)
print("RECOMMENDED THRESHOLDS")
print("="*75)
print("A URL is highly suspicious if it EXCEEDS the Legitimate 90% Max.\n")

for feature in features:
    l_90 = legit[feature].quantile(0.90)
    print(f"• If {feature} > {l_90:.0f}  --> Suspicious")

print("\n✅ Done.")