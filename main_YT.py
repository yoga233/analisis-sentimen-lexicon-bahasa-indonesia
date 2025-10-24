import pandas as pd
import re

# ==========================
# 1️⃣ Baca File CSV
# ==========================
# Ganti path sesuai nama file kamu
file_path = "komentar_out patrick kluivert_X1.csv"
df = pd.read_csv(file_path)

# Tampilkan kolom yang ada (untuk memastikan kolom komentar benar)
print("Kolom dalam file:", df.columns.tolist())

# ==========================
# 2️⃣ Ambil Kolom Komentar
# ==========================
# Asumsi nama kolom komentar adalah 'text' (ubah jika berbeda)
if 'text' in df.columns:
    komentar = df['text'].astype(str)
else:
    raise ValueError("Kolom 'text' tidak ditemukan. Cek nama kolom yang berisi komentar!")

# ==========================
# 3️⃣ Fungsi Preprocessing
# ==========================
def bersihkan_teks(teks):
    teks = teks.lower()  # ubah ke huruf kecil
    teks = re.sub(r"http\S+|www\S+|https\S+", "", teks)  # hapus URL
    teks = re.sub(r"@\w+", "", teks)  # hapus mention
    teks = re.sub(r"[^a-zA-Z0-9\s]", "", teks)  # hapus tanda baca & emoji
    teks = re.sub(r"\s+", " ", teks).strip()  # hapus spasi berlebih
    return teks

# ==========================
# 4️⃣ Terapkan Preprocessing
# ==========================
df['clean_comment'] = komentar.apply(bersihkan_teks)

# ==========================
# 5️⃣ Simpan Hasil
# ==========================
output_path = "komentar_bersih.csv"
df[['clean_comment']].to_csv(output_path, index=False)

print(f"✅ File komentar bersih berhasil disimpan di: {output_path}")
print("\nContoh hasil preprocessing:")
print(df['clean_comment'].head())
