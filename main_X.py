import json
import numpy as np
import pandas as pd
import re
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# === 1. Load JSON ===
with open("komentar_out_patrick_kluivert.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Ambil semua teks komentar
texts = [item["text"] for item in data]
texts = np.array(texts, dtype=str)

# === 2. Sastrawi tools ===
stopword_factory = StopWordRemoverFactory()
stopwords = stopword_factory.get_stop_words()
stemmer = StemmerFactory().create_stemmer()

# === 3. Preprocessing Function ===
def preprocess_text(text):
    # Lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r"http\S+", "", text)
    # Remove mentions and hashtags
    text = re.sub(r"[@#]\w+", "", text)
    # Remove non-alphabetic characters
    text = re.sub(r"[^a-z\s]", " ", text)
    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    
    # Tokenisasi
    tokens = text.split()
    
    # Stopword removal & stemming
    processed_tokens = [stemmer.stem(t) for t in tokens if t not in stopwords]
    
    return processed_tokens

# === 4. Proses semua komentar ===
tokenized = [preprocess_text(text) for text in texts]
preprocessed_texts = [' '.join(tokens) for tokens in tokenized]

# === 5. Simpan ke DataFrame dan CSV ===
df_out = pd.DataFrame({
    'original_text': texts,
    'preprocessed_komentar': preprocessed_texts,
    'tokens': tokenized
})

# Simpan tokens sebagai string agar bisa disimpan di CSV
df_out['tokens'] = df_out['tokens'].apply(str)

# Simpan ke CSV
df_out.to_csv("preprocessed_komentar_kluivert.csv", index=False)

print("✅ Preprocessing selesai. Hasil disimpan ke 'preprocessed_komentar_kluivert.csv'")
