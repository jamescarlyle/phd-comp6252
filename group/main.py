import marimo

__generated_with = "0.23.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import librosa
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import confusion_matrix, classification_report
    import seaborn as sns
    import matplotlib.pyplot as plt
    import marimo as mo

    return (
        DataLoader,
        Dataset,
        F,
        GroupShuffleSplit,
        classification_report,
        confusion_matrix,
        librosa,
        mo,
        nn,
        np,
        os,
        pd,
        plt,
        sns,
        torch,
    )


@app.cell
def _(os):
    RESULTS_FOLDER = './results'
    # Ensure results folders exist.
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    plots_dir = os.path.join(RESULTS_FOLDER, 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    return (plots_dir,)


@app.cell
def _(Dataset, torch):
    class BeeHiveDataset(Dataset):
        def __init__(self, mfcc_dict, metadata_df):
            """
            mfcc_dict: {segment_name -> np.ndarray [120, T]}
            metadata_df: DataFrame with at least ['file name', 'hive temp', 'hive humidity', 'queen presence']
            """
            self.segment_names = list(mfcc_dict.keys())
            self.mfcc_dict = mfcc_dict
            # Precompute index once.
            self.meta_index = metadata_df.set_index('file name')

        def __len__(self):
            return len(self.segment_names)

        def __getitem__(self, idx):
            seg_name = self.segment_names[idx]
            parent_name = seg_name.split('__')[0] + '.raw'

            # MFCC Shape: [120, Time].
            mfcc = torch.tensor(self.mfcc_dict[seg_name], dtype=torch.float32)
            row = self.meta_index.loc[parent_name]

            env_vars = torch.tensor(
                [row['hive temp'], row['hive humidity']],
                dtype=torch.float32
            )
            # 0 = Queenless, 1 = Queenright
            label = torch.tensor(int(row['queen presence']), dtype=torch.long)

            return mfcc, env_vars, label

    return (BeeHiveDataset,)


@app.cell
def _(F, nn, torch):
    class BeeCNN_v1(nn.Module):
        def __init__(self):
            super().__init__()
            # Input: [Batch, 120, Time]
            self.conv1 = nn.Conv1d(120, 32, kernel_size=5, padding=2)
            self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
            self.pool = nn.AdaptiveAvgPool1d(128)

            self.fc1 = nn.Linear(64 * 128 + 2, 64)
            self.fc2 = nn.Linear(64, 2)

        def forward(self, mfcc, env):
            x = F.relu(self.conv1(mfcc))
            x = F.max_pool1d(x, 2)
            x = F.relu(self.conv2(x))
            x = self.pool(x)
            x = torch.flatten(x, 1)

            x = torch.cat((x, env), dim=1)
            x = F.relu(self.fc1(x))
            return self.fc2(x)

    return (BeeCNN_v1,)


@app.cell
def _(F, nn, torch):
    class BeeCNN_v2(nn.Module):
        def __init__(self):
            super().__init__()
            # Layer 1: Extract basic frequency textures
            self.conv1 = nn.Conv1d(120, 32, kernel_size=5, padding=2)
            self.bn1 = nn.BatchNorm1d(32)

            # Layer 2: Extract rhythmic patterns
            self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
            self.bn2 = nn.BatchNorm1d(64)

            # Layer 3: High-level acoustic 'mood'
            self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
            self.bn3 = nn.BatchNorm1d(128)

            # Adaptive pooling to handle 60s clips (approx 2584 frames)
            self.pool = nn.AdaptiveAvgPool1d(64)

            # Metadata projection: Expand 2 features (Temp/Hum) so they don't get 
            # 'lost' when concatenated with the 8192 audio features.
            self.env_proj = nn.Linear(2, 16)

            # Dense layers
            self.fc1 = nn.Linear(128 * 64 + 16, 256)
            self.dropout = nn.Dropout(0.3) 
            self.fc2 = nn.Linear(256, 64)
            self.fc3 = nn.Linear(64, 2)

        def forward(self, mfcc, env):
            # Audio Branch
            x = F.relu(self.bn1(self.conv1(mfcc)))
            x = F.max_pool1d(x, 2)

            x = F.relu(self.bn2(self.conv2(x)))
            x = F.max_pool1d(x, 2)

            x = F.relu(self.bn3(self.conv3(x)))
            x = self.pool(x)
            x = torch.flatten(x, 1)

            # Env Branch: Project metadata to higher dim
            e = F.relu(self.env_proj(env))

            # Fusion
            x = torch.cat((x, e), dim=1)
            x = F.relu(self.fc1(x))
            x = self.dropout(x)
            x = F.relu(self.fc2(x))
            return self.fc3(x)

    return (BeeCNN_v2,)


@app.cell
def _(librosa, np, os):
    def extract_mfccs(
        folder_path,
        csv_out_dir,
        n_mfcc=40,
        fmin=50,
        fmax=2000,
        n_fft=2048,
        hop_length=None
    ):
        """
        Extract MFCC + deltas and cache each [120, T] array as a CSV.

        folder_path: directory of .wav files
        csv_out_dir: directory where per-file CSVs will be written
        """
        # Defaults: number of coefficients 40 for more detail, min frequency 40 Hz for low hum, max frequency for 2000 Hz - above is 
        # wind, fft 2048 for higher resolution.
        os.makedirs(csv_out_dir, exist_ok=True)
        mfcc_data = {}

        for filename in os.listdir(folder_path):
            if not filename.endswith('.wav'):
                continue

            file_path = os.path.join(folder_path, filename)
            y, sr = librosa.load(file_path, sr=None)

            mfccs = librosa.feature.mfcc(
                y=y,
                sr=sr,
                n_mfcc=n_mfcc,
                fmin=fmin,
                fmax=fmax,
                n_fft=n_fft,
                hop_length=hop_length
            )
            delta_mfcc = librosa.feature.delta(mfccs)
            delta2_mfcc = librosa.feature.delta(mfccs, order=2)

            mfcc_all = np.concatenate((mfccs, delta_mfcc, delta2_mfcc), axis=0).astype(np.float32)
            mfcc_data[filename] = mfcc_all

            out_name = os.path.splitext(filename)[0] + '.npz'
            out_path = os.path.join(csv_out_dir, out_name)
            np.savez_compressed(out_path, mfcc=mfcc_all, sr=sr)

        return mfcc_data


    return (extract_mfccs,)


@app.cell
def _(extract_mfccs):
    mfcc_dict = extract_mfccs(folder_path='./sound_files', csv_out_dir='./mfcc')
    return (mfcc_dict,)


@app.cell
def _(pd):
    beehive_dataframe = pd.read_csv('./all_data_updated.csv')
    beehive_dataframe
    return (beehive_dataframe,)


@app.function
def train_epoch(model, loader, criterion, optimizer, device):
        model.train()
        running_train_loss = 0.0
        for mfccs, envs, target in loader:
            mfccs = mfccs.to(device)
            envs = envs.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            output = model(mfccs, envs)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * mfccs.size(0)

        return running_train_loss / len(loader.dataset)


@app.cell
def _(torch):
    def validate(model, loader, criterion, device):
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for mfccs, envs, target in loader:
                mfccs = mfccs.to(device)
                envs = envs.to(device)
                target = target.to(device)

                output = model(mfccs, envs)
                loss = criterion(output, target)
                running_val_loss += loss.item() * mfccs.size(0)

        return running_val_loss / len(loader.dataset)


    return (validate,)


@app.cell
def _(torch):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return (device,)


@app.cell
def _(BeeHiveDataset, DataLoader, GroupShuffleSplit, mfcc_dict, np, torch):
    def prepare_data(dataframe, batch_size):
        # First: split train+val vs test by parent file
        groups = dataframe['file name']
        splitter_outer = GroupShuffleSplit(
            test_size=0.2, n_splits=1, random_state=42
        )
        trainval_idx, test_idx = next(splitter_outer.split(dataframe, groups=groups))

        trainval_meta = dataframe.iloc[trainval_idx].reset_index(drop=True)
        test_meta = dataframe.iloc[test_idx].reset_index(drop=True)

        # Second: split train vs val within train+val
        groups_trainval = trainval_meta['file name']
        splitter_inner = GroupShuffleSplit(
            # A test split of 25% of 80% is 20% overall
            test_size=0.25,  
            n_splits=1,
            random_state=123
        )
        train_idx, val_idx = next(
            splitter_inner.split(trainval_meta, groups=groups_trainval)
        )

        train_meta = trainval_meta.iloc[train_idx].reset_index(drop=True)
        val_meta = trainval_meta.iloc[val_idx].reset_index(drop=True)

        # Helper to filter mfcc_dict by split
        def filter_mfcc_by_meta(mfcc_dict, meta_df):
            valid_files = set(meta_df['file name'].values)
            return {
                k: v for k, v in mfcc_dict.items()
                if (k.split('__')[0] + '.raw') in valid_files
            }

        train_dict = filter_mfcc_by_meta(mfcc_dict, train_meta)
        val_dict = filter_mfcc_by_meta(mfcc_dict, val_meta)
        test_dict = filter_mfcc_by_meta(mfcc_dict, test_meta)

        train_ds = BeeHiveDataset(train_dict, train_meta)
        val_ds = BeeHiveDataset(val_dict, val_meta)
        test_ds = BeeHiveDataset(test_dict, test_meta)

        # Class weights based on training set (precompute index once)
        train_meta_index = train_meta.set_index('file name')
        labels = []
        for name in train_ds.segment_names:
            parent_name = name.split('__')[0] + '.raw'
            labels.append(
                int(train_meta_index.loc[parent_name]['queen presence'])
            )
        labels = np.array(labels, dtype=np.int64)

        class_counts = np.bincount(labels)  # [Count_0, Count_1]
        # Guard in case a class is missing in this split.
        if len(class_counts) < 2:
            # Fallback: no weighting if one class absent.
            class_weights = np.ones(2, dtype=np.float32)
        else:
            class_weights = 1.0 / class_counts

        # Use weighted loss and regular shuffle (simpler than sampler).
        class_weights_t = torch.tensor(
            class_weights, dtype=torch.float32
        )

        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True
        )
        validation_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False
        )
        test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False
        )

        return class_weights_t, train_loader, validation_loader, test_loader

    return (prepare_data,)


@app.cell
def _(device, nn, plots_dir, prepare_data, save_loss_curves, torch, validate):
    def run_experiment(
        mfcc_dict,
        dataframe,
        num_epochs,
        batch_size,
        model,
        model_tag
    ):
        """
        Train BeeCNN_v2 with train/val/test split by parent file,
        save loss curves, and return test labels / predictions.
        """

        class_weights_t, train_loader, validation_loader, test_loader = prepare_data(dataframe, batch_size)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss(weight=class_weights_t.to(device))

        train_losses = []
        val_losses = []

        for epoch in range(num_epochs):
            epoch_train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
            train_losses.append(epoch_train_loss)

            # ---- Validation ----
            epoch_val_loss = validate(model, validation_loader, criterion, device)
            val_losses.append(epoch_val_loss)

            print(
                f'Epoch {epoch+1} | '
                f'Train Loss: {epoch_train_loss:.4f} | '
                f'Validation Loss: {epoch_val_loss:.4f}'
            )

        # Save loss curves
        save_loss_curves(
            train_losses,
            val_losses,
            out_dir=plots_dir,
            model_tag=model_tag
        )

        # ---- Final Test Evaluation ----
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for mfccs, envs, target in test_loader:
                mfccs = mfccs.to(device)
                envs = envs.to(device)
                target = target.to(device)

                output = model(mfccs, envs)
                preds = torch.max(output, 1)[1]
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(target.cpu().numpy())

        return all_labels, all_preds, {
            'train_losses': train_losses,
            'val_losses': val_losses
        }

    return (run_experiment,)


@app.cell
def _(classification_report, confusion_matrix, os, plt, sns):
    def generate_summary(y_true, y_pred, out_dir, model_tag):
        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                    xticklabels=['Queenless (0)', 'Healthy (1)'],
                    yticklabels=['Queenless (0)', 'Healthy (1)'])
        plt.title(f'Bee Hive Status Confusion Matrix - {model_tag}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        png_path = os.path.join(out_dir, f'confusion_matrix_{model_tag}.png')
        plt.tight_layout()
        plt.savefig(png_path)
        plt.close()
    
        # Stats Summary
        report = classification_report(y_true, y_pred, target_names=['Queenless', 'Healthy'])
        print('\n--- FINAL MODEL STATS ---')
        print(report)

        # Calculate False Negative Rate (Critical for Bee Safety)
        # FN is Actual Queenless (0) but Predicted Healthy (1)
        fn = cm[0, 1] 
        total_q = cm[0, 0] + cm[0, 1]
        fnr = (fn / total_q) * 100
        print(f'Danger Metric (Missed Queenless Hives): {fnr:.2f}%')

    return (generate_summary,)


@app.cell
def _(np, os, plt):
    def save_loss_curves(train_losses, val_losses, out_dir, model_tag):
        """
        Save train/validation loss vs epoch curves.

        model_tag: string describing key CNN structure, e.g.
                   'BeeCNNv2_120-32-64-128_AP64'
        """
        os.makedirs(out_dir, exist_ok=True)

        epochs = np.arange(1, len(train_losses) + 1)

        plt.figure(figsize=(6, 4))
        plt.plot(epochs, train_losses, label='Train loss')
        plt.plot(epochs, val_losses, label='Validation loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'Train/Val Loss - {model_tag}')
        plt.legend()
        plt.grid(True)
        png_path = os.path.join(out_dir, f'loss_curves_{model_tag}.png')
        plt.tight_layout()
        plt.savefig(png_path)
        plt.close()

    return (save_loss_curves,)


@app.cell
def _(
    BeeCNN_v1,
    beehive_dataframe,
    device,
    generate_summary,
    mfcc_dict,
    plots_dir,
    run_experiment,
):
    _y_true, _y_pred, _history = run_experiment(
        mfcc_dict,
        beehive_dataframe,
        15,
        32,
        BeeCNN_v1().to(device),
        'BeeCNNv1_120-32-64-128_AP64'
    )

    generate_summary(_y_true, _y_pred, plots_dir, 'BeeCNNv1_120-32-64-128_AP64')
    return


@app.cell
def _(
    BeeCNN_v2,
    beehive_dataframe,
    device,
    generate_summary,
    mfcc_dict,
    plots_dir,
    run_experiment,
):
    _y_true, _y_pred, _history = run_experiment(
        mfcc_dict,
        beehive_dataframe,
        15,
        32,
        BeeCNN_v2().to(device),
        'BeeCNNv2_120-32-64-128_AP64'
    )

    generate_summary(_y_true, _y_pred, plots_dir, 'BeeCNNv2_120-32-64-128_AP64')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    --- FINAL MODEL STATS with simple CNN ---
                  precision    recall  f1-score   support

       Queenless       0.30      0.65      0.41       190
         Healthy       0.93      0.76      0.84      1225

        accuracy                           0.75      1415
       macro avg       0.62      0.71      0.62      1415
    weighted avg       0.85      0.75      0.78      1415

    Danger Metric (Missed Queenless Hives): 34.74%
    """)
    return


if __name__ == "__main__":
    app.run()
