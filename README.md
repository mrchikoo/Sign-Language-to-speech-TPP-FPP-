<div align="center">

# Sign Language to Speech

**Real-time sign recognition from first- and third-person camera views, turned into spoken English sentences.**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hands%20%2B%20Pose-0097A7)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Transformers-T5-FFD21E?logo=huggingface&logoColor=black)

</div>

## Overview

A Flask web app that watches a webcam, recognises signed words with LSTM networks, assembles them into a grammatical sentence with a fine-tuned T5 model, and speaks the result aloud with text-to-speech. It supports two viewpoints:

- **First-person (FPP)**: hands only, as seen from the signer's own perspective.
- **Third-person (TPP)**: body pose plus hands, as seen by an observer facing the signer.

## How it works

1. **Capture**: OpenCV reads the webcam (640x480) and streams annotated frames to the browser as MJPEG.
2. **Keypoints**: MediaPipe extracts landmarks per frame.
   - FPP: left + right hand, 2 x 21 x 3 = **126** features.
   - TPP: 33 pose landmarks (x, y, z, visibility) + both hands = **258** features.
3. **Word classifier**: a sliding window of the last 30 frames is fed to an LSTM model.
   - FPP: `LSTM(64) -> LSTM(64) -> Dense(64) -> softmax`, 18 classes (hello, good, morning, thank you, name, you, I, work, engineer, from, okay, fine, mumbai, how, what, who, fullstop, no).
   - TPP: `LSTM(128) -> BN -> Dropout -> LSTM(64) -> BN -> Dropout -> Dense(64) -> Dropout -> softmax` with L2 regularisation, 11 classes (hello, good, morning, mumbai, from, you, name, I, no, stop, fullstop).
   - A word is accepted when it is stable over the last predictions and its confidence exceeds 0.7, with a 3-second cooldown.
4. **Sentence generation**: when the `fullstop` sign is detected, the collected words are de-duplicated and passed to a fine-tuned **T5** seq2seq model (Hugging Face Transformers) that turns the word sequence into a proper sentence.
5. **Speech**: the sentence is spoken by `pyttsx3` on a background worker thread, and the app pauses ~5 seconds before the next sentence.

The app exposes routes for landing, login/signup pages, the video stream (`/fpvideo`), camera start/stop, and `/switch_model` to toggle between first- and third-person models.

## Tech stack

Python, Flask, TensorFlow/Keras, MediaPipe (Hands, Pose), OpenCV, NumPy, Hugging Face Transformers (T5), pyttsx3.

## Setup

```bash
git clone https://github.com/mrchikoo/Sign-Language-to-speech-TPP-FPP-.git
cd Sign-Language-to-speech-TPP-FPP-
pip install flask tensorflow mediapipe opencv-python numpy transformers pyttsx3
```

Before running, edit the hard-coded model paths near the top of `main.py` (currently Windows paths such as `C:\Users\naiyy\OneDrive\Desktop\sign\...`) to point at your own files:

- `first_pov_model` weights: `model_epoch_24.h5`
- `third_pov_model` weights: `model_epoch_1298.h5` (included in this repo)
- fine-tuned T5 model + tokenizer directory

Then:

```bash
python main.py
```

and open `http://127.0.0.1:5000/`.

## Repository contents

| File | Description |
|------|-------------|
| `main.py` | Flask app: model definitions, MediaPipe pipeline, T5 sentence step, TTS, routes |
| `model_epoch_1298.h5` | Trained weights for the third-person (pose + hands) LSTM |

## Limitations

- **Incomplete repo**: the HTML templates (`landing.html`, `index.html`, `login.html`, `signup.html`), the first-person weights (`model_epoch_24.h5`) and the fine-tuned T5 model are **not** included, so the app will not run out of the box.
- Vocabulary is small (18 / 11 signs), demonstrated for a fixed set of phrases such as introductions.
- Login/signup are placeholders: they validate input but do not store or authenticate users. `app.secret_key` is a placeholder and should be replaced.
- The weights are saved with `load_weights`, so the architecture in `main.py` must match exactly.
- No accuracy figures are reported here.
