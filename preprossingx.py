# === Import library ===
import pandas as pd
import numpy as np
import re
import json
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# === 1. Baca file JSON ===
with open("komentar_out_patrick_kluivert.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Konversi ke DataFrame
df = pd.DataFrame(data)

# === 2. Pastikan kolom teks ada ===
if 'text' not in df.columns:
    raise KeyError("Kolom 'text' tidak ditemukan di file JSON!")

# Ganti nama kolom agar konsisten
df.rename(columns={'text': 'komentar'}, inplace=True)

# Ambil hanya kolom komentar
df = df[['komentar']].copy()
df['komentar'] = df['komentar'].astype(str)

# === 3. Bersihkan teks ===
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean'] = df['komentar'].apply(clean_text)

# === 4. Stopword Removal ===
stop_factory = StopWordRemoverFactory()
stopwords = set(stop_factory.get_stop_words())

def remove_stopwords(text):
    return ' '.join([word for word in text.split() if word not in stopwords])

df['no_stopword'] = df['clean'].apply(remove_stopwords)

# === 5. Stemming dengan Sastrawi ===
stem_factory = StemmerFactory()
stemmer = stem_factory.create_stemmer()

df['stemmed'] = df['no_stopword'].apply(stemmer.stem)

# === 6. Tokenisasi ===
def tokenize(text):
    return np.array(text.split())

df['tokens'] = df['stemmed'].apply(tokenize)

# === 7. Simpan hasil preprocessing ===
hasil = df[['komentar', 'tokens']]
hasil.to_csv("hasil_preprocessing.csv", index=False, encoding='utf-8')

# === 8. Tampilkan contoh hasil ===
print("===== Contoh hasil preprocessing =====")
print(hasil.head())
print("\n✅ Preprocessing selesai! File disimpan sebagai 'hasil_preprocessing.csv'")
