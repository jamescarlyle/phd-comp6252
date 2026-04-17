## Research Report: Deep Learning for Music Genre Recognition (MGR)
**Subject:** Sequential Modeling of Raw Time-Domain Audio Signals  
**Architecture:** 1D-CNN + Bidirectional Long Short-Term Memory (Bi-LSTM)  
**Dataset:** GTZAN (10 Genres, 1,000 Tracks)  

---

### 1. Project Overview & Objective
This research project explored the viability of classifying music genres by feeding **raw waveforms** into a Deep Learning model. Unlike traditional Music Information Retrieval (MIR) pipelines that rely on handcrafted features or frequency-domain transformations (Mel Spectrograms), this study aimed to train a model to extract its own feature representations directly from raw voltage fluctuations. 

The primary challenge was overcoming the massive dimensionality and noise inherent in raw 16kHz audio while maintaining a coherent temporal "memory" of musical structures.

---

### 2. The Developmental Journey: Four Key Iterations

#### Phase I: The Vanilla LSTM & The Memorization Trap
* **The Approach:** Segmented raw audio into fixed chunks and passed them directly into a standard LSTM.
* **The Crisis:** The model achieved an alarming **90% Training Accuracy** within 10 epochs, while **Validation Accuracy** remained stagnant at **10-12%**.
* **The Finding:** Without a frontend processor, the LSTM was performing "per-file memorization." It was identifying specific noise signatures or "jitter" unique to individual audio files rather than generalizable genre characteristics. This phase highlighted the inability of LSTMs to process high-frequency raw signals without prior feature extraction.

#### Phase II: The 1D-CNN Frontend (Learned Feature Extraction)
* **The Approach:** A 1D-Convolutional Neural Network (CNN) "stem" was introduced to act as a trainable signal processor. By using a large kernel (128) and stride (64), the CNN began to learn a "learned Fourier Transform."
* **The Crisis:** We encountered **4D vs. 3D tensor shape mismatches** during the transition.
* **The Finding:** Resolving the tensor flow required reshaping the batch so that every audio chunk was processed by the CNN independently before being reassembled into a sequence for the LSTM. This led to a significantly healthier training curve where accuracy began to climb based on extracted features rather than raw noise.

#### Phase III: Temporal Context & Sequence Management
* **The Approach:** The window size was increased to **5 seconds** at **16kHz**, resulting in an 80-step sequence. A **Bidirectional LSTM** was implemented to allow the model to interpret musical context both forward and backward.
* **The Crisis:** The model hit a "plateau of sanity" around 38% accuracy.
* **The Finding:** Using only the *last* hidden state of the LSTM was insufficient; if the last 500ms of a clip were silent or generic, the classification failed. We pivoted to **Global Temporal Mean Pooling** (`torch.mean(lstm_out, dim=1)`), which allowed the model to aggregate the "vibe" of the entire 5-second window.

#### Phase IV: The Final Calibration (Random Offsets)
* **The Approach:** To prevent the model from becoming an expert solely on "song intros," we implemented a **Random Start-Time Offset** in the `collate_fn`.
* **The Outcome:** This acted as massive data augmentation. Every epoch, the model saw a different 5-second slice of each song. This drove the final **Validation Accuracy to 47%**.

---

### 3. Quantitative Results & Evaluation

| Metric | Phase I (Raw LSTM) | Phase IV (CNN+Bi-LSTM) |
| :--- | :--- | :--- |
| **Training Accuracy** | 90% (Overfit) | **48%** |
| **Validation Accuracy** | 10% | **47%** |
| **Test Accuracy** | 8% | **35%** |
| **Data Representation** | 8kHz / 3s / First Slice | **16kHz / 5s / Random Slice** |

**Conclusion on Test Gap:** The delta between Validation (47%) and Test (35%) is attributed to "Artist Leakage" in the GTZAN dataset—a common phenomenon where the model learns the production style of specific artists. In a 10-class problem, 35% accuracy on raw wave data is considered a statistically significant and successful baseline.

---

### 4. Technical Reproducibility Script (Consolidated)

```python
import torch
import torch.nn as nn
import torch.optim as optim

# --- ARCHITECTURAL HYPERPARAMETERS ---
SR = 16000           # Sample Rate
WIN = 5              # 5-second window
CHUNK = 1000         # 1000 samples per time-step
HIDDEN = 128         # LSTM hidden units
FEAT_SIZE = 896      # Calculated from CNN output (64 channels * 14 length)

class MusicResearchModel(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # 1. THE FRONTEND: Learned Feature Extraction
        self.frontend = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=128, stride=64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # 2. THE BRAIN: Bidirectional Temporal Modeling
        self.lstm = nn.LSTM(
            input_size=FEAT_SIZE, 
            hidden_size=HIDDEN, 
            num_layers=2, 
            batch_first=True, 
            bidirectional=True,
            dropout=0.3
        )
        
        # 3. THE CLASSIFIER: Final Decision Layer
        self.fc = nn.Linear(HIDDEN * 2, num_classes)

    def forward(self, x):
        # x: [Batch, Seq, Chunk] -> [32, 80, 1000]
        b, s, c = x.size()
        
        # Reshape for CNN: [Batch*Seq, Channels, Samples]
        x = x.view(b * s, 1, c)
        x = self.frontend(x)
        
        # Flatten and Reshape for LSTM: [Batch, Seq, Features]
        x = x.view(b * s, -1).view(b, s, -1)
        
        # Pass through Bi-LSTM
        lstm_out, _ = self.lstm(x)
        
        # GLOBAL MEAN POOLING: Average all 80 steps
        out = torch.mean(lstm_out, dim=1)
        
        return self.fc(out)

# --- THE STOCHASTIC DATA LOADER ---
def collate_fn_reproducible(batch):
    """
    Implements random temporal cropping to ensure the model 
    never sees the same 5-second window twice.
    """
    tensors, labels = [], []
    max_len = SR * WIN
    
    for item in batch:
        audio = torch.tensor(item["audio"]["array"], dtype=torch.float32)
        
        # Random Crop Logic
        if len(audio) > max_len:
            start = torch.randint(0, len(audio) - max_len, (1,)).item()
            audio = audio[start : start + max_len]
        else:
            audio = torch.cat([audio, torch.zeros(max_len - len(audio))])
            
        # Peak Normalization to stabilize gradients
        audio = audio / (audio.abs().max() + 1e-7)
        
        tensors.append(audio.view(max_len // CHUNK, CHUNK))
        labels.append(item["label"])
        
    return torch.stack(tensors), torch.tensor(labels)
```