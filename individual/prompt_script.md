### Reproducible Model Script (PyTorch)

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# --- CONFIGURATION ---
SAMPLE_RATE = 16000
MAX_AUDIO_LENGTH = SAMPLE_RATE * 5 # 5 Seconds
CHUNK_SIZE = 1000
HIDDEN_SIZE = 128
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-3

# --- DATA PROCESSING ---
def collate_fn(batch):
    tensors = []
    labels = []
    seq_len = MAX_AUDIO_LENGTH // CHUNK_SIZE

    for item in batch:
        raw_audio = torch.tensor(item["audio"]["array"], dtype=torch.float32)

        # RANDOM TEMPORAL OFFSET (The "Infinite Data" Hack)
        if len(raw_audio) > MAX_AUDIO_LENGTH:
            max_start = len(raw_audio) - MAX_AUDIO_LENGTH
            start = torch.randint(0, max_start, (1,)).item()
            raw_audio = raw_audio[start : start + MAX_AUDIO_LENGTH]
        elif len(raw_audio) < MAX_AUDIO_LENGTH:
            padding = torch.zeros(MAX_AUDIO_LENGTH - len(raw_audio))
            raw_audio = torch.cat((raw_audio, padding))

        # Peak Normalization
        if raw_audio.abs().max() > 0:
            raw_audio = raw_audio / raw_audio.abs().max()

        chunked_audio = raw_audio.view(seq_len, CHUNK_SIZE)
        tensors.append(chunked_audio)
        labels.append(item["label"])

    return torch.stack(tensors), torch.tensor(labels, dtype=torch.long)

# --- MODEL ARCHITECTURE ---
class RawAudioLSTM(nn.Module):
    def __init__(self, hidden_size, num_classes):
        super().__init__()
        # Trainable Feature Extractor
        self.frontend = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=128, stride=64), 
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # LSTM input_size is 896 (64 channels * 14 length per chunk)
        self.lstm = nn.LSTM(
            input_size=896, 
            hidden_size=hidden_size, 
            num_layers=2, 
            batch_first=True, 
            bidirectional=True,
            dropout=0.3
        )
        
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        batch_size, seq_len, chunk_size = x.size()
        
        # CNN Frontend
        x = x.view(batch_size * seq_len, 1, chunk_size)
        x = self.frontend(x)
        x = x.view(batch_size * seq_len, -1)
        x = x.view(batch_size, seq_len, -1)
        
        # Bi-LSTM
        lstm_out, _ = self.lstm(x)
        
        # GLOBAL TEMPORAL MEAN POOLING
        out = torch.mean(lstm_out, dim=1)
        
        return self.fc(out)

# --- INITIALIZATION ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RawAudioLSTM(hidden_size=HIDDEN_SIZE, num_classes=10).to(device)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
criterion = nn.CrossEntropyLoss()