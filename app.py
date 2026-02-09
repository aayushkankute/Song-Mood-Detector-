import streamlit as st
import librosa
import numpy as np
import joblib
import base64
import os

st.set_page_config(
    page_title="Song Mood Detector",
    page_icon="🎧",
    layout="centered"
)

def set_bg():
    try:
        with open("/Users/aayush/Desktop/music ml project/song_mood_detector_v1/assets/cover.png", "rb") as f:
            data = base64.b64encode(f.read()).decode()

        st.markdown(
            f"""
            <style>
            .stApp {{
                background-image: url("data:image/png;base64,{data}");
                background-size: cover;
                background-position: center;
                background-repeat: no-repeat;
            }}
            </style>
            """,
            unsafe_allow_html=True
        )
    except FileNotFoundError:
        pass

set_bg()

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Montserrat:wght@300;600;700&display=swap" rel="stylesheet">

<style>
html, body, [class*="css"] {
    font-family: 'Montserrat', sans-serif;
    color: white;
}

.block-container {
    text-align: center;
    margin-top: 5vh;
}

/* GLASS CARD */
.glass {
    background: rgba(255,255,255,0.12);
    backdrop-filter: blur(22px);
    border-radius: 24px;
    border: 1px solid rgba(255,255,255,0.25);
    box-shadow: 0 10px 40px rgba(0,0,0,0.35);
    padding: 30px;
    margin: 25px auto;
    max-width: 520px;
}

/* uploader */
[data-testid="stFileUploader"] {
    width: 100%;
}

[data-testid="stFileUploader"] section {
    border: 2px dashed rgba(255,255,255,0.35) !important;
    background: rgba(255,255,255,0.05) !important;
    border-radius: 14px;
}
</style>
""", unsafe_allow_html=True)

model = joblib.load("mood_model.pkl")

st.title("Song Mood Detector")
st.caption("Audio ML model • built by Aayush")


st.markdown("### Upload a track")

uploaded_file = st.file_uploader(
    "",
    type=["mp3", "wav"],
    label_visibility="collapsed"
)

if uploaded_file is not None:

    with open("temp.mp3", "wb") as f:
        f.write(uploaded_file.read())

    with st.spinner("Analyzing audio..."):
        y, sr = librosa.load("temp.mp3", duration=30)

        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        tempo = float(tempo)

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_mean = np.mean(mfcc)
        mfcc_var = np.var(mfcc)

        rms = np.mean(librosa.feature.rms(y=y))
        centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))

        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        chroma_mean = np.mean(chroma)
        chroma_var = np.var(chroma)

        rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))

        features = np.array([[
            tempo,
            mfcc_mean,
            mfcc_var,
            rms,
            centroid,
            chroma_mean,
            chroma_var,
            rolloff
        ]])

        pred = model.predict(features)[0]

    st.markdown(f"""
    <div class="glass">
        <div style="font-size:14px; opacity:0.7;">Predicted Mood</div>
        <div style="font-size:46px; font-weight:700; margin:15px 0;">
            {str(pred).upper()}
        </div>
    </div>
    """, unsafe_allow_html=True)

    if os.path.exists("temp.mp3"):
        os.remove("temp.mp3")

st.markdown("---")

col1, col2, col3 = st.columns([1,2,1])

with col2:
    try:
        with open("/Users/aayush/Desktop/music ml project/song_mood_detector_v1/assets/me.jpg", "rb") as img:
            b64 = base64.b64encode(img.read()).decode()

        st.markdown(
            f"""
            <div style="display:flex; justify-content:center;">
                <img src="data:image/png;base64,{b64}"
                style="
                    width:140px;
                    height:140px;
                    border-radius:50%;
                    object-fit:cover;
                    border:3px solid rgba(255,255,255,0.7);
                    box-shadow: 0 0 25px rgba(255,255,255,0.25);
                ">
            </div>
            """,
            unsafe_allow_html=True
        )
    except:
        pass

    st.markdown(
        "<h4 style='text-align:center; margin-top:10px;'>Aayush Kankute — "
        "1st Year CSE @ IIIT Dharwad</h4>",
        unsafe_allow_html=True
    )
