"""Aplikasi Streamlit: estimasi nilai ujian dari kebiasaan mahasiswa."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent  # path relatif, aman di laptop dan Streamlit Cloud

st.set_page_config(page_title="Tebak Nilai Ujianmu", page_icon="🎓")


@st.cache_resource
def muat_model():
    model = joblib.load(BASE / "model_terbaik.pkl")
    info = json.loads((BASE / "info_model.json").read_text())
    return model, info


try:
    model, info = muat_model()
except FileNotFoundError as e:
    st.error(f"File tidak ditemukan: {e.filename}. Taruh model_terbaik.pkl dan info_model.json satu folder dengan app.py.")
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat (cek versi library sesuai requirements.txt): {e}")
    st.stop()

LABEL = {
    "age": "Umur",
    "gender": "Jenis kelamin",
    "study_hours_per_day": "Jam belajar per hari",
    "social_media_hours": "Jam media sosial per hari",
    "netflix_hours": "Jam nonton Netflix per hari",
    "part_time_job": "Kerja paruh waktu?",
    "attendance_percentage": "Persentase kehadiran (%)",
    "sleep_hours": "Jam tidur per hari",
    "diet_quality": "Kualitas pola makan",
    "exercise_frequency": "Olahraga per minggu (kali)",
    "parental_education_level": "Pendidikan orang tua",
    "internet_quality": "Kualitas internet",
    "mental_health_rating": "Kesehatan mental (1-10)",
    "extracurricular_participation": "Ikut ekstrakurikuler?",
}
TEKS = {
    "Female": "Perempuan", "Male": "Laki-laki", "Other": "Lainnya",
    "Yes": "Ya", "No": "Tidak", "Poor": "Buruk", "Fair": "Cukup",
    "Average": "Sedang", "Good": "Baik", "None": "Tidak ada",
    "High School": "SMA", "Bachelor": "S1", "Master": "S2",
}
BULAT = ["age", "exercise_frequency", "mental_health_rating"]

st.title("🎓 Tebak Nilai Ujianmu")
st.write("Isi kebiasaan harianmu, lalu tekan **Hitung Estimasi**.")

nilai = {}
with st.form("form_input"):
    kolom = st.columns(2)
    for i, nama in enumerate(info["kolom"]):
        with kolom[i % 2]:
            if nama in info["kategori"]:
                nilai[nama] = st.selectbox(
                    LABEL.get(nama, nama), info["kategori"][nama],
                    format_func=lambda x: TEKS.get(x, x),
                )
            else:
                bawah, atas = info["rentang"][nama]
                if nama in BULAT:
                    nilai[nama] = st.slider(LABEL[nama], int(bawah), int(atas), int((bawah + atas) / 2))
                else:
                    nilai[nama] = st.slider(LABEL.get(nama, nama), bawah, atas, round((bawah + atas) / 2, 1), 0.1)
    tombol = st.form_submit_button("Hitung Estimasi")

if tombol:
    total_jam = sum(nilai[k] for k in ["study_hours_per_day", "social_media_hours", "netflix_hours", "sleep_hours"])
    if total_jam > 24:
        st.warning("Total jam belajar, media sosial, Netflix, dan tidur lebih dari 24 jam. Cek lagi isianmu.")
    else:
        try:
            hasil = float(model.predict(pd.DataFrame([nilai]))[0])
        except Exception as e:
            st.error(f"Prediksi gagal: {e}")
        else:
            hasil = min(max(hasil, 0), 100)
            st.success(f"Estimasi nilai ujian: **{hasil:.1f} / 100**")

with st.expander("Informasi model"):
    st.write(f"Model: **{info['nama_model']}**")
    a, b, c = st.columns(3)
    a.metric("MAE", f"{info['mae']:.2f}")
    b.metric("RMSE", f"{info['rmse']:.2f}")
    c.metric("R²", f"{info['r2']:.3f}")
    st.write("Angka di atas berasal dari evaluasi data uji (20% dataset), bukan jaminan akurasi untuk setiap orang.")

st.caption("Untuk tugas kuliah. Hasil hanya perkiraan dari dataset, bukan penentu nilai asli.")
