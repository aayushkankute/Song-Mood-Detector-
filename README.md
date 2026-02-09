# 🎧 Song Mood Detector

A machine learning web app that analyzes audio features from a song and predicts its mood in real time.

Built with Python, Librosa, Scikit-learn, and deployed using Streamlit.

**Live App:**  
https://songmooddetector.streamlit.app  

**GitHub:**  
https://github.com/aayushkankute/Song-Mood-Detector-

---

## 🚀 Features
- Upload any `.mp3` or `.wav` file  
- Extracts advanced audio features  
- Predicts song mood instantly  
- Clean glass-UI interface  
- Fully deployed ML web app  

---

## 🧠 Model & Feature Engineering

This project focuses on classical audio feature extraction + ML deployment.

**Model:** RandomForest Classifier  

**Features used:**
- Tempo (BPM)
- MFCC mean & variance  
- RMS energy  
- Spectral centroid  
- Spectral rolloff  
- Chroma mean  
- **Chroma variance** (used to capture harmonic variation across time)

The addition of chroma variance helps capture how harmonic content changes over a track, which improves mood classification beyond basic chroma averages.

---

## 📊 Performance (v1)
- Train accuracy: ~78%  
- Test accuracy: ~67%  

This is the first deployed version.  
Future versions will improve performance using:
- better dataset balancing  
- more feature statistics  
- deep learning audio embeddings  

---


## 💻 Run Locally

```bash
git clone https://github.com/aayushkankute/Song-Mood-Detector-.git
cd Song-Mood-Detector-
pip install -r requirements.txt
streamlit run app.py
