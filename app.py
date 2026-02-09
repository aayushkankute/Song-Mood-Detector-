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

# ---------- BACKGROUND ----------
def set_bg():
    try:
        with open("assets/cover.png", "rb") as f:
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
    except:
        pass

set_bg()

# ---------- STYLES ----------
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

/* ---------- UPLOADER GLASS ---------- */
[data-testid="stFileUploader"] section {
    background: rgba(255,255,255,0.12) !important;
    backdrop-filter: blur(20px);
    border-radius: 24px;
    border: 1px solid rgba(255,255,255,0.25);
    padding: 35px;
    box-shadow: 0 10px 40px rgba(0,0,0,0.35);
}

# /* dashed area */
# [data-testid="stFileUploader"] section > div {
#     border: 2px dashed rgba(255,255,255,0.45) !important;
#     background: rgba(255,255,255,0.05) !important;
#     border-radius: 16px;
#     padding: 25px;
# }

/* center text */
[data-testid="stFileUploader"] label {
    text-align:center !important;
    width:100%;
}

/* center button */
[data-testid="stFileUploader"] button {
    margin: 10px auto !important;
    display:block;
}

/* ---------- RESULT CARD ---------- */
.glass {
    background: rgba(255,255,255,0.12);
    backdrop-filter: blur(22px);
    border-radius: 24px;
    border: 1px solid rgba(255,255,255,0.25);
    box-shadow: 0 10px 40px rgba(0,0,0,0.35);
    padding: 40px;
    margin: 35px auto;
    max-width: 520px;
    text-align:center;
}
            
</style>
""", unsafe_allow_html=True)

# ---------- MODEL ----------
model = joblib.load("mood_model.pkl")

# ---------- HEADER ----------
st.title("Song Mood Detector")
st.caption("Audio ML model • built by Aayush")

# st.markdown("### Upload a track")

# # ----- GLASS UPLOADER TITLE -----
# st.markdown("""
# <div style="
#     background: rgba(255,255,255,0.12);
#     backdrop-filter: blur(20px);
#     border-radius: 24px;
#     border: 1px solid rgba(255,255,255,0.25);
#     padding: 30px;
#     max-width: 520px;
#     margin: 20px auto;
#     text-align:center;
# ">
#     <div style="font-size:22px; font-weight:600; margin-bottom:15px;">
#         Upload a track
#     </div>
# </div>
# """, unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "",
    type=["mp3", "wav"],
    label_visibility="collapsed"
)


# ---------- PROCESS ----------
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
        <div style="font-size:16px; opacity:0.7;">Predicted Mood</div>
        <div style="font-size:60px; font-weight:800; margin-top:10px;">
            {str(pred).upper()}
        </div>
    </div>
    """, unsafe_allow_html=True)

    if os.path.exists("temp.mp3"):
        os.remove("temp.mp3")

# ---------- PROFILE ----------
st.markdown("---")

col1, col2, col3 = st.columns([1,2,1])

with col2:
    try:
        with open("assets/me.jpg", "rb") as img:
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
        "<h4 style='text-align:center; margin-top:10px;'>Aayush Kankute — 1st Year CSE @ IIIT Dharwad</h4>",
        unsafe_allow_html=True
    )
