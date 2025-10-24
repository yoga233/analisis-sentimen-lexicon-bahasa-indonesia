"""
====================================================
Analisis Sentimen Lexicon-Based (Bahasa Indonesia)
====================================================
Menggunakan kamus dengan format: [word, weight]
====================================================
"""

# === Import library ===
import pandas as pd
import numpy as np
import string

# === 1. Baca file hasil preprocessing ===
try:
    df = pd.read_csv("hasil_preprocessing.csv", encoding='utf-8')
    print("📄 Kolom di file komentar:", df.columns.tolist())
except Exception as e:
    raise FileNotFoundError(f"Gagal membaca hasil_preprocessing.csv: {e}")

# === 2. Baca file kamus sentimen (Excel) ===
dict_path = "Indonesian_Sentiment_Lexicon.xlsx"
try:
    kamus = pd.read_excel(dict_path)
    print("📘 Kolom di file kamus:", kamus.columns.tolist())
except Exception as e:
    raise FileNotFoundError(f"Gagal membaca {dict_path}: {e}")

# === 3. Ambil daftar kata positif dan negatif dari weight ===
if not {'word', 'weight'}.issubset(kamus.columns):
    raise KeyError("Kamus harus memiliki kolom 'word' dan 'weight'!")

kamus['word'] = kamus['word'].astype(str).str.lower()

positive_words = kamus.loc[kamus['weight'] > 0, 'word'].tolist()
negative_words = kamus.loc[kamus['weight'] < 0, 'word'].tolist()

print(f"🟢 Jumlah kata positif: {len(positive_words)}")
print(f"🔴 Jumlah kata negatif: {len(negative_words)}")

# === 4. Fungsi parsing token ===
def parse_tokens(token_str):
    token_str = str(token_str)
    token_str = token_str.replace('[', '').replace(']', '').replace("'", '').replace('"', '')
    tokens = [w.lower().strip(string.punctuation) for w in token_str.split() if w.strip(string.punctuation)]
    return tokens

df['tokens'] = df['tokens'].apply(parse_tokens)

# === 5. Analisis sentimen ===
def analyze_sentiment(tokens):
    pos_found = [w for w in tokens if w in positive_words]
    neg_found = [w for w in tokens if w in negative_words]
    pos_count, neg_count = len(pos_found), len(neg_found)

    if pos_count > neg_count:
        sentimen = 'positif'
    elif neg_count > pos_count:
        sentimen = 'negatif'
    elif pos_count == 0 and neg_count == 0:
        sentimen = 'netral'
    else:
        sentimen = 'positif'

    return pd.Series({
        'sentimen': sentimen,
        'kata_positif': ', '.join(pos_found),
        'kata_negatif': ', '.join(neg_found),
        'jumlah_positif': pos_count,
        'jumlah_negatif': neg_count,
        'skor_sentimen': pos_count - neg_count
    })

print("\n⚙️  Sedang menganalisis sentimen...")
hasil_sentimen = df['tokens'].apply(analyze_sentiment)
df = pd.concat([df, hasil_sentimen], axis=1)

# === 6. Kolom komentar utama ===
komentar_col = 'komentar'
if komentar_col not in df.columns:
    alternatif = [c for c in df.columns if c not in hasil_sentimen.columns and c != 'tokens']
    komentar_col = alternatif[0] if alternatif else df.columns[0]
    print(f"⚠️ Kolom 'komentar' tidak ditemukan. Menggunakan '{komentar_col}'.")

# === 7. Simpan hasil ===
output_cols = [
    komentar_col,
    'sentimen',
    'skor_sentimen',
    'jumlah_positif',
    'jumlah_negatif',
    'kata_positif',
    'kata_negatif'
]

output_path = "hasil_sentimen_detail.csv"
df[output_cols].to_csv(output_path, index=False, encoding='utf-8-sig')

print(f"\n📁 Hasil analisis disimpan ke: {output_path}")
print(df[output_cols].head())

# === 8. Ringkasan hasil ===
total = len(df)
print("\n📊 Rangkuman Analisis Sentimen")
print(f"Total komentar     : {total}")
print(f"Positif : {(df['sentimen']=='positif').sum()}")
print(f"Negatif : {(df['sentimen']=='negatif').sum()}")
print(f"Netral  : {(df['sentimen']=='netral').sum()}")
print(f"Jumlah kata positif: {df['jumlah_positif'].sum()}")
print(f"Jumlah kata negatif: {df['jumlah_negatif'].sum()}")

print("\n✅ Analisis sentimen selesai!")
