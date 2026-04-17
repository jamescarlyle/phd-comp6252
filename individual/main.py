# /// script
# [tool.marimo.runtime]
# auto_instantiate = false
# ///

import marimo

__generated_with = "0.23.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Group imports.
    """)
    return


@app.cell
def _():
    import marimo as mo
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.utils.data as td
    import torchvision as tv
    import datasets as hfds
    import matplotlib.pyplot as plt
    import sklearn.metrics as sm
    import numpy as np
    import os
    import torchcodec
    from datasets import Dataset, Audio, ClassLabel, Features, Value, concatenate_datasets, load_dataset
    import torchaudio

    return (
        Audio,
        ClassLabel,
        Dataset,
        Features,
        concatenate_datasets,
        hfds,
        mo,
        nn,
        optim,
        os,
        plt,
        sm,
        td,
        torch,
        torchaudio,
        tv,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Set up constants and global variables.
    """)
    return


@app.cell
def _():
    SPECTOGRAMS_DIR = "./Data/images_original/"
    AUDIO_DIR = "./Data/genres_original/"

    IMAGE_RESIZE = 180
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-2

    SEED = 42
    EPOCHS = 10
    TRAIN_RATIO = 0.7
    VALIDATION_RATIO = 0.2
    TEST_RATIO = 1 - TRAIN_RATIO - VALIDATION_RATIO

    INPUT_SIZE = 3 * IMAGE_RESIZE * IMAGE_RESIZE
    HIDDEN1_SIZE = 512
    HIDDEN2_SIZE = 256

    # Allow frequencies to 8KHz
    SAMPLE_RATE = 16000
    CHUNK_SIZE = 1000
    MAX_AUDIO_LENGTH = 32768 

    # Configuration for cGAN
    LATENT_DIM = 100
    EMBED_DIM = 50
    return (
        AUDIO_DIR,
        BATCH_SIZE,
        CHUNK_SIZE,
        EMBED_DIM,
        EPOCHS,
        HIDDEN1_SIZE,
        HIDDEN2_SIZE,
        IMAGE_RESIZE,
        INPUT_SIZE,
        LATENT_DIM,
        LEARNING_RATE,
        MAX_AUDIO_LENGTH,
        SAMPLE_RATE,
        SEED,
        SPECTOGRAMS_DIR,
        TEST_RATIO,
        TRAIN_RATIO,
        VALIDATION_RATIO,
        WEIGHT_DECAY,
    )


@app.cell
def _(nn):
    cross_entropy_criterion = nn.CrossEntropyLoss()
    # Use logits + BCEWithLogitsLoss for cGAN
    bce_logits_criterion = nn.BCEWithLogitsLoss()
    return bce_logits_criterion, cross_entropy_criterion


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Use a GPU if available, otherwise fallback to CPU.
    """)
    return


@app.cell
def _(SEED, torch):
    torch.manual_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    return (device,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Define utility functions.
    """)
    return


@app.cell
def _(CHUNK_SIZE, IMAGE_RESIZE, MAX_AUDIO_LENGTH, os, torch, tv):
    # For spectograms.
    transformer = tv.transforms.Compose([
        tv.transforms.Resize((IMAGE_RESIZE, IMAGE_RESIZE)),
        tv.transforms.ToTensor(),
        tv.transforms.Normalize(mean=[0.5, 0.5, 0.5],
                             std=[0.5, 0.5, 0.5]),
    ])

    # For audio files.
    def is_file_valid(audio_file):
        path = audio_file.get("path") or audio_file["audio"].get("path")
        if path and "jazz.00054.wav" in path:
            return False
        if not (path and os.path.exists(path)):
            return False
        return True

    def collate_fn(batch):
        """Pads, truncates, and reshapes the raw audio into chunks for the LSTM."""
        tensors = []
        labels = []
        seq_len = MAX_AUDIO_LENGTH // CHUNK_SIZE

        for item in batch:
            # Get raw float array from the audio dictionary.
            raw_audio = torch.tensor(item["audio"]["array"], dtype=torch.float32)

            # Truncate or pad with zeros to ensure consistent length.
            if len(raw_audio) > MAX_AUDIO_LENGTH:
                # Pick a random 3-second window instead of the first 3 seconds
                max_start = len(raw_audio) - MAX_AUDIO_LENGTH
                start = torch.randint(0, max_start, (1,)).item()
                raw_audio = raw_audio[start : start + MAX_AUDIO_LENGTH]
            elif len(raw_audio) < MAX_AUDIO_LENGTH:
                padding = torch.zeros(MAX_AUDIO_LENGTH - len(raw_audio))
                raw_audio = torch.cat((raw_audio, padding))

            # Reshape: (MAX_AUDIO_LENGTH) -> (seq_length, CHUNK_SIZE)
            chunked_audio = raw_audio.view(seq_len, CHUNK_SIZE)

            tensors.append(chunked_audio)
            labels.append(item["label"])

        return torch.stack(tensors), torch.tensor(labels, dtype=torch.long)

    return collate_fn, is_file_valid, transformer


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Network architecture definitions.
    """)
    return


@app.cell
def _(nn):
    # A fully connected network with two hidden layers.
    class Net1(nn.Module):
        def __init__(self, input_size, hidden1, hidden2, num_classes):
            super().__init__()
            self.network = nn.Sequential(
                nn.Flatten(),
                # Hidden layer 1.
                nn.Linear(input_size, hidden1),
                nn.ReLU(),
                # Hidden layer 2.
                nn.Linear(hidden1, hidden2),
                nn.ReLU(),
                # Output layer.
                nn.Linear(hidden2, num_classes),
            )

        def forward(self, x):
            return self.network(x)

    return (Net1,)


@app.cell
def _(nn):
    # A convolutional network shown in Figure 1, with parameters chosen.
    class Net2(nn.Module):
        def __init__(self, in_channels, num_classes):
            super().__init__()
            self.network = nn.Sequential(
                # Conv1 input is (*,3,180,180). Goal is to learn 32 features.
                nn.Conv2d(in_channels, out_channels=32, kernel_size=3, padding=1),
                nn.ReLU(),
                # Conv2
                nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
                nn.ReLU(),
                # MaxPool 1; 180×180 becomes 90×90.
                nn.MaxPool2d(kernel_size=2, stride=2),
                # Conv3
                nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
                nn.ReLU(),
                # Conv4
                nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1),
                nn.ReLU(),
                # MaxPool 2; 90×90 becomes 45×45.
                nn.MaxPool2d(kernel_size=2, stride=2),
                # Now flatten.
                nn.Flatten(),
                # Blue: fully connected + ReLU, out_features = 256.
                nn.Linear(in_features=128 * 45 * 45, out_features=256),
                nn.ReLU(),
                # Green: fully connected → output
                nn.Linear(in_features=256, out_features=num_classes)
            )

        def forward(self, x):
            return self.network(x)

    return (Net2,)


@app.cell
def _(nn):
    # A convolutional neural network with batch normalisation.
    class Net3(nn.Module):
        def __init__(self, in_channels, num_classes):
            super().__init__()
            self.network = nn.Sequential(
                # Conv block 1
                nn.Conv2d(in_channels, out_channels=32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                # Conv block 2
                nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
                # Conv block 3
                nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                # Conv block 4
                nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Flatten(),
                nn.Linear(in_features=128 * 45 * 45, out_features=256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Linear(in_features=256, out_features=num_classes)
            )

        def forward(self, x):
            return self.network(x)

    return (Net3,)


@app.cell
def _(nn, torch):
    # A long-short-term memory neural network.
    class RawAudioLSTM(nn.Module):
        def __init__(self, hidden_size, num_classes):
            super().__init__()
            # 1D-CNN Frontend
            self.frontend = nn.Sequential(
                nn.Conv1d(1, 64, kernel_size=128, stride=64), 
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(0.2)
            )

            # New LSTM input_size is 896 (64 channels * 14 length)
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
            # x shape: (batch, seq_len, chunk_size) -> (32, 24, 1000)
            batch_size, seq_len, chunk_size = x.size()

            # Flatten Batch & Seq for the CNN: (Batch*Seq, Channels, Chunk)
            # Shape: (768, 1, 1000)
            x = x.view(batch_size * seq_len, 1, chunk_size)

            # Extract Features
            # Shape: (768, 64, 14)
            x = self.frontend(x)

            # Flatten CNN output for LSTM input
            # Shape: (768, 896)
            x = x.view(batch_size * seq_len, -1)

            # Reshape back for LSTM: (Batch, Seq, Features).
            # Shape: (32, 24, 896)
            x = x.view(batch_size, seq_len, -1)

            # LSTM and Classifier.
            # _, (hn, _) = self.lstm(x)
            lstm_out, (hn, _) = self.lstm(x)

            # Concatenate the last forward state (second to last index) and the last backward state (last index).
            # return self.fc(torch.cat((hn[-2,:,:], hn[-1,:,:]), dim=1))        
            return self.fc(torch.mean(lstm_out, dim=1))

    return (RawAudioLSTM,)


@app.cell
def _(EMBED_DIM, LATENT_DIM, MAX_AUDIO_LENGTH, NUM_CLASSES, nn, torch):
    # Conditional generator / descriminator models.
    class ConditionalGenerator(nn.Module):
        def __init__(self):
            super().__init__()
            self.label_emb = nn.Embedding(NUM_CLASSES, EMBED_DIM)
            self.fc1 = nn.Linear(LATENT_DIM + EMBED_DIM, 1024 * 128)

            self.conv_layers = nn.Sequential(
                nn.Unflatten(1, (1024, 128)),

                nn.ConvTranspose1d(1024, 512, 25, stride=4, padding=11, output_padding=1),
                nn.BatchNorm1d(512),
                nn.ReLU(True),

                nn.ConvTranspose1d(512, 256, 25, stride=4, padding=11, output_padding=1),
                nn.BatchNorm1d(256),
                nn.ReLU(True),

                nn.ConvTranspose1d(256, 128, 25, stride=4, padding=11, output_padding=1),
                nn.BatchNorm1d(128),
                nn.ReLU(True),

                nn.ConvTranspose1d(128, 1, 25, stride=4, padding=11, output_padding=1),
                nn.Tanh()
            )

        def forward(self, z, labels):
            c = self.label_emb(labels)
            x = torch.cat([z, c], dim=1)
            x = self.fc1(x)
            return self.conv_layers(x)


    class ConditionalDiscriminator(nn.Module):
        def __init__(self):
            super().__init__()
            self.label_emb = nn.Embedding(NUM_CLASSES, EMBED_DIM)

            self.convs = nn.Sequential(
                nn.Conv1d(1, 64, 25, stride=4, padding=11),
                nn.LeakyReLU(0.2, inplace=True),

                nn.Conv1d(64, 128, 25, stride=4, padding=11),
                nn.BatchNorm1d(128),
                nn.LeakyReLU(0.2, inplace=True),

                nn.Conv1d(128, 256, 25, stride=4, padding=11),
                nn.BatchNorm1d(256),
                nn.LeakyReLU(0.2, inplace=True),
            )

            with torch.no_grad():
                dummy = torch.zeros(1, 1, MAX_AUDIO_LENGTH)
                conv_out = self.convs(dummy)
                self.flatten_size = conv_out.flatten(1).shape[1]
                print("dummy conv_out:", conv_out.shape, "flatten_size:", self.flatten_size)

            self.fc = nn.Linear(self.flatten_size + EMBED_DIM, 1)

        def forward(self, x, labels):
            feat = self.convs(x).flatten(1)
            c = self.label_emb(labels)
            return self.fc(torch.cat([feat, c], dim=1))


    return ConditionalDiscriminator, ConditionalGenerator


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Load and classify Mel spectograms.
    """)
    return


@app.cell
def _(SPECTOGRAMS_DIR, transformer, tv):
    # ImageFolder maps the folder structure of dataset to numerical labels.
    full_spectogram_dataset = tv.datasets.ImageFolder(root=SPECTOGRAMS_DIR, transform=transformer)
    GENRE_NAMES = full_spectogram_dataset.classes 
    GENRE_TO_INDEX = {name: i for i, name in enumerate(GENRE_NAMES)}
    INDEX_TO_GENRE = {i: name for i, name in enumerate(GENRE_NAMES)}
    NUM_CLASSES = len(GENRE_NAMES)
    print(f"Classes ({NUM_CLASSES}): {GENRE_NAMES}")
    print(f"Total samples: {len(full_spectogram_dataset)}")
    return GENRE_NAMES, NUM_CLASSES, full_spectogram_dataset


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Split spectograms into train, validate and test.
    """)
    return


@app.cell
def _(
    BATCH_SIZE,
    SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    full_spectogram_dataset,
    td,
    torch,
):
    train_spectogram, validation_spectogram, test_spectogram = td.random_split(
        full_spectogram_dataset,
        [TRAIN_RATIO, VALIDATION_RATIO, TEST_RATIO],
        generator=torch.Generator().manual_seed(SEED)
    )

    print(f"Spectograms: Train: {len(train_spectogram)} | Val: {len(validation_spectogram)} | Test: {len(test_spectogram)}")

    train_spectogram_loader = td.DataLoader(train_spectogram, batch_size=BATCH_SIZE, shuffle=True)
    validation_spectogram_loader = td.DataLoader(validation_spectogram, batch_size=BATCH_SIZE, shuffle=True)
    test_spectogram_loader = td.DataLoader(test_spectogram, batch_size=BATCH_SIZE, shuffle=True)
    return (
        test_spectogram_loader,
        train_spectogram_loader,
        validation_spectogram_loader,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Load audio samples.
    """)
    return


@app.cell
def _(AUDIO_DIR, SAMPLE_RATE, hfds, is_file_valid):
    full_audio_dataset = hfds.load_dataset("audiofolder", data_dir=AUDIO_DIR, split="train")
    full_audio_dataset = full_audio_dataset.cast_column("audio", hfds.Audio(decode=False))
    full_audio_dataset = full_audio_dataset.filter(is_file_valid)
    # 16kHz sampling rate creates a sequence of 480,000 steps. Downsample to reduce data for LSTM network.
    full_audio_dataset = full_audio_dataset.cast_column("audio", hfds.Audio(decode=True, sampling_rate=SAMPLE_RATE))
    full_audio_dataset.set_format("torch")
    classes_audio = full_audio_dataset.features["label"].names
    num_classes_audio = len(classes_audio)
    return classes_audio, full_audio_dataset, num_classes_audio


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Split audio samples into train, validation and test.
    """)
    return


@app.cell
def _(BATCH_SIZE, SEED, collate_fn, full_audio_dataset, td):
    train_test_dict = full_audio_dataset.train_test_split(test_size=0.3, stratify_by_column="label", seed=SEED)
    train_audio = train_test_dict["train"]
    test_valid_dict = train_test_dict["test"].train_test_split(test_size=1/3, stratify_by_column="label", seed=SEED)
    validation_audio = test_valid_dict['train']
    test_audio = test_valid_dict['test']

    print(f"Audio: Train: {len(train_audio)} | Val: {len(validation_audio)} | Test: {len(test_audio)}")

    train_audio_loader = td.DataLoader(dataset=train_audio, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    validation_audio_loader = td.DataLoader(dataset=validation_audio, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    test_audio_loader = td.DataLoader(dataset=test_audio, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    return test_audio_loader, train_audio_loader, validation_audio_loader


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Methods for training and evaluation.
    """)
    return


@app.cell
def _(device, torch):
    def train_epoch(model, loader, criterion, optimizer):
        model.train()
        total_loss, correct = 0.0, 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
        n = len(loader.dataset)
        return total_loss / n, correct / n

    def evaluate(model, loader, criterion):
        model.eval()
        total_loss, correct = 0.0, 0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                total_loss += loss.item() * images.size(0)
                correct += (outputs.argmax(1) == labels).sum().item()
        n = len(loader.dataset)
        return total_loss / n, correct / n

    return evaluate, train_epoch


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Methods for experiment execution and plotting.
    """)
    return


@app.cell
def _(EPOCHS, device, evaluate, optim, plt, sm, torch, train_epoch):
    def run_experiment(model, criterion, num_epochs, optimizer, train_loader, validation_loader, test_loader):
        print(f"Training for {num_epochs} epochs")

        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

        history = {"training_loss": [], "training_accuracy": [],
                   "validation_loss":   [], "validation_accuracy":   []}

        for epoch in range(1, num_epochs + 1):
            tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer)
            vl_loss, vl_acc = evaluate(model, validation_loader, criterion)
            scheduler.step()

            history["training_loss"].append(tr_loss)
            history["training_accuracy"].append(tr_acc)
            history["validation_loss"].append(vl_loss)
            history["validation_accuracy"].append(vl_acc)

            if (epoch * 10) % num_epochs == 0:
                print(f"Epoch [{epoch}/{num_epochs}] Training Loss:{tr_loss:.4f} Accuracy:{tr_acc:.2f} Validation Loss:{vl_loss:.4f} Accuracy:{vl_acc:.2f}")

        test_loss, test_accuracy = evaluate(model, test_loader, criterion)
        print(f"Test Loss: {test_loss:.4f}  Test Accuracy: {test_accuracy:.2f}")
        return history, test_accuracy

    def plot_metrics(model_name, title, run_metrics):
        epochs_range = range(1, EPOCHS + 1)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f"{title} Training – {EPOCHS} Epochs", fontsize=14)

        axes[0].plot(epochs_range, run_metrics["training_loss"], label="Training Loss")
        axes[0].plot(epochs_range, run_metrics["validation_loss"],label="Validation Loss")
        axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()

        axes[1].plot(epochs_range, [a*100 for a in run_metrics["training_accuracy"]], label="Training Accuracy")
        axes[1].plot(epochs_range, [a*100 for a in run_metrics["validation_accuracy"]], label="Validation Accuracy")
        axes[1].set_title("Accuracy (%)"); axes[1].set_xlabel("Epoch"); axes[1].legend()

        plt.tight_layout()
        plot_path = f"./diagrams/learning_{model_name}_{EPOCHS}_epochs.png"
        plt.savefig(plot_path, dpi=120)
        plt.close()
        print(f"Learning plot saved to {plot_path}")

    def plot_confusion_matrix(model, model_name, title, test_loader, classes):
        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                all_preds.extend(outputs.argmax(1).cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        cm = sm.confusion_matrix(all_labels, all_preds)
        fig, ax = plt.subplots(figsize=(10, 8))
        disp = sm.ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
        disp.plot(cmap='Blues', ax=ax, xticks_rotation='vertical')
        plt.title(f"{title} Confusion Matrix")

        plot_path = f"./diagrams/confusion_{model_name}_{EPOCHS}_epochs.png"
        plt.savefig(plot_path, dpi=120, bbox_inches='tight')
        plt.close()
        print(f"Confusion matrix plot saved to {plot_path}")

    return plot_confusion_matrix, plot_metrics, run_experiment


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Run Net1, fully connected network with two hidden layers.
    """)
    return


@app.cell
def _(
    EPOCHS,
    GENRE_NAMES,
    HIDDEN1_SIZE,
    HIDDEN2_SIZE,
    INPUT_SIZE,
    LEARNING_RATE,
    NUM_CLASSES,
    Net1,
    cross_entropy_criterion,
    device,
    optim,
    plot_confusion_matrix,
    plot_metrics,
    run_experiment,
    test_spectogram_loader,
    train_spectogram_loader,
    validation_spectogram_loader,
):
    _title = "Fully connected network with two hidden layers"
    _prefix = "Net1"
    _network = Net1(INPUT_SIZE, HIDDEN1_SIZE, HIDDEN2_SIZE, NUM_CLASSES).to(device)
    _optimizer = optim.Adam(_network.parameters(), lr=LEARNING_RATE)
    _run_metrics, _test_accuracy = run_experiment(_network, cross_entropy_criterion, EPOCHS, _optimizer, train_spectogram_loader, validation_spectogram_loader, test_spectogram_loader)
    plot_metrics(_prefix, _title, _run_metrics)
    plot_confusion_matrix(_network, _prefix, _title, test_spectogram_loader, GENRE_NAMES)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Run Net2, simple convolutional network depicted in Figure 1.
    """)
    return


@app.cell
def _(
    EPOCHS,
    GENRE_NAMES,
    LEARNING_RATE,
    NUM_CLASSES,
    Net2,
    cross_entropy_criterion,
    device,
    optim,
    plot_confusion_matrix,
    plot_metrics,
    run_experiment,
    test_spectogram_loader,
    train_spectogram_loader,
    validation_spectogram_loader,
):
    _title = "Simple convolutional network depicted in Figure 1"
    _prefix = "Net2"
    _network = Net2(in_channels=3, num_classes=NUM_CLASSES).to(device)
    _optimizer = optim.Adam(_network.parameters(), lr=LEARNING_RATE)
    _run_metrics, _test_accuracy = run_experiment(_network, cross_entropy_criterion, EPOCHS, _optimizer, train_spectogram_loader, validation_spectogram_loader, test_spectogram_loader)
    plot_metrics(_prefix, _title, _run_metrics)
    plot_confusion_matrix(_network, _prefix, _title, test_spectogram_loader, GENRE_NAMES)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Run Net3, convolutional network with batch normalisation.
    """)
    return


@app.cell
def _(
    EPOCHS,
    GENRE_NAMES,
    LEARNING_RATE,
    NUM_CLASSES,
    Net3,
    cross_entropy_criterion,
    device,
    optim,
    plot_confusion_matrix,
    plot_metrics,
    run_experiment,
    test_spectogram_loader,
    train_spectogram_loader,
    validation_spectogram_loader,
):
    _title = "Convolutional network with batch normalisation"
    _prefix = "Net3"
    _network = Net3(in_channels=3, num_classes=NUM_CLASSES).to(device)
    _optimizer = optim.Adam(_network.parameters(), lr=LEARNING_RATE)
    _run_metrics, _test_accuracy = run_experiment(_network, cross_entropy_criterion, EPOCHS, _optimizer, train_spectogram_loader, validation_spectogram_loader, test_spectogram_loader)
    plot_metrics(_prefix, _title, _run_metrics)
    plot_confusion_matrix(_network, _prefix, _title, test_spectogram_loader, GENRE_NAMES)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Run Net4, CNN with batch normalisation and RMSProp optimizer.
    """)
    return


@app.cell
def _(
    EPOCHS,
    GENRE_NAMES,
    LEARNING_RATE,
    NUM_CLASSES,
    Net3,
    cross_entropy_criterion,
    device,
    optim,
    plot_confusion_matrix,
    plot_metrics,
    run_experiment,
    test_spectogram_loader,
    train_spectogram_loader,
    validation_spectogram_loader,
):
    _title = "CNN with batch normalisation and RMSProp optimizer"
    _prefix = "Net4"
    _network = Net3(in_channels=3, num_classes=NUM_CLASSES).to(device)
    _optimizer = optim.RMSprop(_network.parameters(), lr=LEARNING_RATE)
    _run_metrics, _test_accuracy = run_experiment(_network, cross_entropy_criterion, EPOCHS, _optimizer, train_spectogram_loader, validation_spectogram_loader, test_spectogram_loader)
    plot_metrics(_prefix, _title, _run_metrics)
    plot_confusion_matrix(_network, _prefix, _title, test_spectogram_loader, GENRE_NAMES)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Run Net5, LSTM network.
    """)
    return


@app.cell
def _(
    EPOCHS,
    LEARNING_RATE,
    RawAudioLSTM,
    WEIGHT_DECAY,
    classes_audio,
    cross_entropy_criterion,
    device,
    num_classes_audio,
    optim,
    plot_confusion_matrix,
    plot_metrics,
    run_experiment,
    test_audio_loader,
    train_audio_loader,
    validation_audio_loader,
):
    # Initialize and run experiment
    _title = "LSTM-based network for music classification"
    _model_name = "NetLSTM"
    # input_size=CHUNK_SIZE, 
    _model = RawAudioLSTM(hidden_size=128, num_classes=num_classes_audio).to(device)
    _optimizer = optim.Adam(_model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    _run_metrics, _test_accuracy = run_experiment(_model, cross_entropy_criterion, EPOCHS, _optimizer, train_loader=train_audio_loader, validation_loader=validation_audio_loader, test_loader=test_audio_loader)
    plot_metrics(_model_name, _title, _run_metrics)
    plot_confusion_matrix(model=_model, model_name=_model_name, title=_title, test_loader=test_audio_loader, classes=classes_audio)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Add GAN generation of audio samples.
    """)
    return


@app.cell
def _(
    Audio,
    BATCH_SIZE,
    ClassLabel,
    ConditionalDiscriminator,
    ConditionalGenerator,
    Dataset,
    EPOCHS,
    Features,
    GENRE_NAMES,
    LATENT_DIM,
    LEARNING_RATE,
    MAX_AUDIO_LENGTH,
    NUM_CLASSES,
    SAMPLE_RATE,
    bce_logits_criterion,
    concatenate_datasets,
    device,
    full_audio_dataset,
    td,
    torch,
):
    # Assume these exist from the previous code:
    # SAMPLE_RATE, MAX_AUDIO_LENGTH, BATCH_SIZE, LEARNING_RATE, GENRE_NAMES, NUM_CLASSES, full_audio_dataset

    # Define the expected features matching the original dataset
    features = Features({
        "audio": Audio(sampling_rate=SAMPLE_RATE),
        "label": ClassLabel(names=GENRE_NAMES)
    })


    # Training methods.
    def gan_collate_fn(batch):
        tensors, labels = [], []
        for item in batch:
            audio = torch.tensor(item["audio"]["array"], dtype=torch.float32)
            if len(audio) > MAX_AUDIO_LENGTH:
                start = torch.randint(0, len(audio) - MAX_AUDIO_LENGTH, (1,)).item()
                audio = audio[start: start + MAX_AUDIO_LENGTH]
            else:
                audio = torch.nn.functional.pad(audio, (0, MAX_AUDIO_LENGTH - len(audio)))

            # per-sample normalization to [-1, 1]
            audio = audio / (torch.max(torch.abs(audio)) + 1e-7)
            tensors.append(audio.unsqueeze(0))
            labels.append(item["label"])
        return torch.stack(tensors), torch.tensor(labels, dtype=torch.long)

    loader = td.DataLoader(
        full_audio_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=gan_collate_fn
    )

    netG = ConditionalGenerator().to(device)
    netD = ConditionalDiscriminator().to(device)
    optG = torch.optim.Adam(netG.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))
    optD = torch.optim.Adam(netD.parameters(), lr=LEARNING_RATE * 0.1, betas=(0.5, 0.999))

    with torch.no_grad():
        real_audio, real_labels = next(iter(loader))
        z = torch.randn(real_audio.size(0), LATENT_DIM, device=device)
        fake_audio = netG(z, real_labels.to(device))
        print("real:", real_audio.shape)
        print("fake:", fake_audio.shape)

    print(f"Training cGAN on ({device}).")

    for epoch in range(EPOCHS):
        for i, (real_audio, real_labels) in enumerate(loader):
            real_audio = real_audio.to(device)
            real_labels = real_labels.to(device)
            b_size = real_audio.size(0)

            #  Train Discriminator.
            netD.zero_grad()

            # Use one-sided label smoothing for real labels: [0.8, 1.0].
            real_targets = torch.empty(b_size, 1, device=device).uniform_(0.8, 1.0)
            fake_targets = torch.zeros(b_size, 1, device=device)

            out_real = netD(real_audio, real_labels)
            lossD_real = bce_logits_criterion(out_real, real_targets)

            noise = torch.randn(b_size, LATENT_DIM, device=device)
            fake_audio = netG(noise, real_labels)

            out_fake = netD(fake_audio.detach(), real_labels)
            lossD_fake = bce_logits_criterion(out_fake, fake_targets)

            lossD = lossD_real + lossD_fake
            lossD.backward()
            optD.step()

            #  Train Generator.
            netG.zero_grad()

            out_g = netD(fake_audio, real_labels)
            valid_targets = torch.ones(b_size, 1, device=device)  # no smoothing for G target
            lossG = bce_logits_criterion(out_g, valid_targets)

            lossG.backward()
            optG.step()

        print(f"Epoch {epoch} | LossD: {lossD.item():.4f} | LossG: {lossG.item():.4f}")

    # Sound generation.
    print("Generating balanced augmented data.")
    synthetic_items = []
    samples_per_genre = 2

    with torch.no_grad():
        for genre_idx in range(NUM_CLASSES):
            gen_labels = torch.full(
                (samples_per_genre,),
                genre_idx,
                dtype=torch.long,
                device=device
            )
            noise = torch.randn(samples_per_genre, LATENT_DIM, device=device)
            fakes = netG(noise, gen_labels).cpu().squeeze(1).numpy()

            for audio_arr in fakes:
                synthetic_items.append({
                    "audio": {"array": audio_arr, "sampling_rate": SAMPLE_RATE},
                    "label": genre_idx
                })

    # Create Dataset with explicit ClassLabel features.
    gen_ds = Dataset.from_list(synthetic_items, features=features)

    # Combine with original.
    augmented_dataset = concatenate_datasets([full_audio_dataset, gen_ds]).shuffle(seed=42)
    print(f"Final Dataset Size: {len(augmented_dataset)}")
    return (gen_ds,)


@app.cell
def _(gen_ds, os, torch, torchaudio):
    # Directory to save the generated files
    OUTPUT_DIR = "generated_audio"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    def save_dataset_as_audio(dataset, output_dir):
        print(f"Saving {len(dataset)} files to {output_dir}...")

        for i, row in enumerate(dataset):
            # Access the audio array and sample rate
            audio_data = row["audio"]["array"]
            sr = row["audio"]["sampling_rate"]
            label = row["label"]

            # Convert to tensor if it isn't one already
            audio_tensor = torch.tensor(audio_data).unsqueeze(0)

            # Define filename: genre_index_sample_i.wav
            filename = f"sample_{i}_label_{label}.wav"
            save_path = os.path.join(output_dir, filename)

            # Save to disk
            torchaudio.save(save_path, audio_tensor, sr)

    # Execute the save
    save_dataset_as_audio(gen_ds, OUTPUT_DIR)
    return


if __name__ == "__main__":
    app.run()
