import os

# Content for the Markdown file
md_content = """# MFCC Extraction for Bee Colony Acoustic Analysis

This document summarizes the optimal parameters for extracting Mel-frequency Cepstral Coefficients (MFCCs) from bee hive audio data to detect colony health, swarming, or queen presence.

# MFCC Summary: Turning Sound into Data

## What is MFCC?
**Mel-Frequency Cepstral Coefficients (MFCCs)** are a compact representation of audio. Think of them as a "fingerprint" of a sound that highlights what the human ear finds important while discarding useless noise.

---

## The Recipe (The Process)
1.  **Windowing:** Slice the 1 second of audio into tiny overlapping frames (usually 20-30ms long).
2.  **Mel Scale:** Warp the frequencies to match human hearing (we hear low-pitch differences better than high-pitch).
3.  **Logarithm:** Adjust for loudness (humans perceive volume logarithmically, not linearly).
4.  **DCT (The Cepstrum):** Smooth out the data to capture the "shape" of the vocal tract (the words) rather than the exact pitch.

---

## Data Breakdown for 1 Second of Speech
To accurately capture human speech, the data is usually structured as follows:

| Component | Standard Value | Description |
| :--- | :--- | :--- |
| **Frame Rate** | 100 frames/sec | Based on a 10ms "step" between windows. |
| **Static Coefficients** | 12 - 13 | The core "shape" of the sound per frame. |
| **Deltas & Delta-Deltas** | +26 | Measures how the sound is changing over time. |
| **Total per Frame** | **39** | The industry standard for speech recognition. |

### Final Count
* **Total Data Points:** ~3,900 coefficients per second of audio.

---

## Why use MFCC?
* **Efficiency:** Reduces a complex raw audio wave into a small list of meaningful numbers.
* **Accuracy:** It focuses on the vocal tract shape, making it perfect for **Siri, Alexa, and Voice ID**.
* **Robustness:** It ignores frequencies humans can't hear, making the system less sensitive to high-pitched background noise.

## 1. Why Bee Audio is Unique
Standard MFCC settings are optimized for human speech (300Hz–8kHz). Bee colony noise is significantly lower in frequency and relies on subtle harmonic textures.
* **Primary Frequency Range:** 100 Hz to 600 Hz.
* **Key Events:** Queen "piping," swarming "roars," and defensive "hissing."

## 2. Recommended Extraction Parameters

| Parameter | Recommended Value | Justification |
| :--- | :--- | :--- |
| **`n_mfcc`** | **20 – 40** | Captures finer spectral detail than the standard 13 used for speech. |
| **`fmin`** | **50 Hz** | Essential to capture the fundamental "thrum" of wingbeats. |
| **`fmax`** | **2,000 Hz** | Filters out high-frequency environmental noise (wind, birds) not relevant to bees. |
| **`n_fft`** | **2048 or 4096** | Higher FFT size provides better frequency resolution in the low-end spectrum. |
| **`sr` (Sample Rate)** | **22,050 Hz** | Sufficient for the 2kHz cap; saves processing power and memory. |

## 3. Feature Engineering Best Practices

### Delta and Delta-Delta Coefficients
Static MFCCs capture the "power" at specific frequencies. However, bee behavior is often defined by **temporal change**.
* **Deltas:** Capture the first-order derivative (velocity of change).
* **Delta-Deltas:** Capture the second-order derivative (acceleration).
* *Use Case:* Detecting the onset of a swarm "roar."

### Pre-Processing
* **Noise Floor:** If the hive is near mechanical noise, apply a High-Pass Filter (HPF) at 75 Hz to remove power-grid hum.
* **Normalization:** Always normalize feature vectors before feeding them into a Machine Learning model to account for varying microphone distances from the cluster.

## 4. Implementation Snippet (Librosa)
```python
mfccs = librosa.feature.mfcc(
    y=audio_signal, 
    sr=22050, 
    n_mfcc=40, 
    fmin=50, 
    fmax=2000, 
    n_fft=2048
)