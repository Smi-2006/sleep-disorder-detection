import streamlit as st
import numpy as np
import librosa
import os

st.set_page_config(page_title="Sleep Disorder Audio Analyzer", page_icon="💤", layout="centered")

st.markdown("""
    <style>
    .main {
        background-color: #f7fbff;
        padding: 20px;
        border-radius: 15px;
    }
    .stApp {
        background-image: linear-gradient(to bottom right, #dceefb, #fef9f9);
        font-family: 'Segoe UI', sans-serif;
    }
    .title {
        font-size: 36px;
        color: #4b6cb7;
        font-weight: bold;
        text-align: center;
        padding: 10px 0;
    }
    .subtitle {
        font-size: 20px;
        color: #666;
        text-align: center;
        margin-top: -10px;
        padding-bottom: 20px;
    }
    .metric-box {
        background-color: #ffffff;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        box-shadow: 0 0 10px rgba(0,0,0,0.05);
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🌙 Sleep Disorder Audio Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload your sleep audio and let it detect possible sleep disorders</div>', unsafe_allow_html=True)

DISORDER_FEATURES = {
    "Snoring": {"freq_range": (5, 200), "zcr_range": (0.01, 0.11), "rms_range": (0.18, 0.35), "silence_ratio": (0.0, 0.15)},
    "Bruxism": {"freq_range": (1000, 1200), "zcr_range": (0.08, 0.14), "rms_range": (0.07, 0.10), "silence_ratio": (0.4, 0.75)},
    "Sleep Talking": {"freq_range": (200, 400), "zcr_range": (0.03, 0.05), "rms_range": (0.20, 0.28), "silence_ratio": (0.0, 0.1)},
    "Sleep Apnea": {"freq_range": (50, 90), "zcr_range": (0.03, 0.06), "rms_range": (0.30, 0.33), "silence_ratio": (0.40, 0.55)},
}

def analyze_audio(file_path):
    y, sr = librosa.load(file_path, sr=None)
    fft_spectrum = np.fft.fft(y)
    freqs = np.fft.fftfreq(len(fft_spectrum), 1 / sr)
    magnitude = np.abs(fft_spectrum)
    dominant_freq = abs(freqs[np.argmax(magnitude[:len(magnitude)//2])])

    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    rms_energy = librosa.feature.rms(y=y)[0]
    max_rms_energy = np.max(rms_energy)

    silence_threshold = 0.002
    silent_frames = rms_energy < silence_threshold
    silence_ratio = np.mean(silent_frames)

    detected_disorder = "Unknown"
    for disorder, features in DISORDER_FEATURES.items():
        if (
            features['freq_range'][0] <= dominant_freq <= features['freq_range'][1] and
            features['zcr_range'][0] <= zcr <= features['zcr_range'][1] and
            features['rms_range'][0] <= max_rms_energy <= features['rms_range'][1] and
            features['silence_ratio'][0] <= silence_ratio <= features['silence_ratio'][1]
        ):
            detected_disorder = disorder
            break

    result = {
        "Detected Disorder": detected_disorder,
        "Dominant Frequency (Hz)": f"{dominant_freq:.2f}",
        "Zero Crossing Rate": f"{zcr:.5f}",
        "RMS Energy (Max)": f"{max_rms_energy:.5f}",
        "Silence Ratio": f"{silence_ratio:.2f}"
    }

    return result

uploaded_file = st.file_uploader("📂 Upload a WAV audio file", type=["wav"])

if uploaded_file is not None:
    with st.spinner("🧠 Analyzing your audio..."):
        temp_path = "temp.wav"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.read())

        analysis = analyze_audio(temp_path)

        st.success("✅ Analysis Complete!")

        st.markdown("## 🔍 Analysis Summary")
        st.markdown('<div class="main">', unsafe_allow_html=True)

        st.markdown(f"<div class='metric-box'><strong>🩺 Detected Disorder:</strong> <span style='color:#d64550;'>{analysis['Detected Disorder']}</span></div>", unsafe_allow_html=True)
        st.markdown(f"<div class='metric-box'><strong>🎧 Dominant Frequency:</strong> {analysis['Dominant Frequency (Hz)']} Hz</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='metric-box'><strong>📈 Zero Crossing Rate:</strong> {analysis['Zero Crossing Rate']}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='metric-box'><strong>⚡ RMS Energy (Max):</strong> {analysis['RMS Energy (Max)']}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='metric-box'><strong>🔕 Silence Ratio:</strong> {analysis['Silence Ratio']}</div>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        with open("sleep_disorder_analysis.txt", "a") as file:
            file.write(f"\nFile: {uploaded_file.name}\n")
            for k, v in analysis.items():
                file.write(f"{k}: {v}\n")
            file.write("-" * 40 + "\n")

        os.remove(temp_path)

else:
    st.info("👆 Upload a .wav file above to get started.")
