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

    return (
        DataLoader,
        Dataset,
        F,
        GroupShuffleSplit,
        WeightedRandomSampler,
        classification_report,
        confusion_matrix,
        librosa,
        nn,
        np,
        os,
        pd,
        plt,
        sns,
        torch,
    )


@app.cell
def _(Dataset, F, nn, torch):
    class BeeHiveDataset(Dataset):
        def __init__(self, mfcc_dict, metadata_df):
            self.segment_names = list(mfcc_dict.keys())
            self.mfcc_dict = mfcc_dict
            self.metadata = metadata_df.set_index('file name')

        def __len__(self):
            return len(self.segment_names)

        def __getitem__(self, idx):
            seg_name = self.segment_names[idx]
            parent_name = seg_name.split('__')[0] + ".raw"

            # MFCC Shape: [120, Time]
            mfcc = torch.tensor(self.mfcc_dict[seg_name], dtype=torch.float32)
            row = self.metadata.loc[parent_name]

            env_vars = torch.tensor([row['hive temp'], row['hive humidity']], dtype=torch.float32)
            # 0 = Queenless, 1 = Queenright
            label = torch.tensor(int(row['queen presence']), dtype=torch.long)

            return mfcc, env_vars, label

    class BeeCNN(nn.Module):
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

    return BeeCNN, BeeHiveDataset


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

            # Layer 3: High-level acoustic "mood"
            self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
            self.bn3 = nn.BatchNorm1d(128)

            # Adaptive pooling to handle 60s clips (approx 2584 frames)
            self.pool = nn.AdaptiveAvgPool1d(64)

            # Metadata projection: Expand 2 features (Temp/Hum) so they don't get 
            # "lost" when concatenated with the 8192 audio features.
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
    def extract_mfccs(folder_path, n_mfcc=40, fmin=50, fmax=2000, n_fft=2048):
        # Defaults: number of coefficients 40 for more detail, min frequency 40 Hz for low hum, max frequency for 2000 Hz - above is wind, fft 2048 for higher resolution.
        mfcc_data = {}
        for filename in os.listdir(folder_path):
            if filename.endswith('.wav'):
                file_path = os.path.join(folder_path, filename)
                y, sr = librosa.load(file_path, sr=None)
                # Keep the 2D shape: [n_mfcc, time_frames]
                mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, fmin=fmin, fmax=fmax, n_fft=n_fft)
                delta_mfcc = librosa.feature.delta(mfccs)
                delta2_mfcc = librosa.feature.delta(mfccs, order=2)            
                mfcc_data[filename] = np.concatenate((mfccs, delta_mfcc, delta2_mfcc), axis=0)
        return mfcc_data

    return (extract_mfccs,)


@app.cell
def _(extract_mfccs):
    mfcc_dict = extract_mfccs('./dlt-cw2-data/sound_files/sound_files')
    mfcc_dict
    return (mfcc_dict,)


@app.cell
def _(pd):
    beehive_dataframe = pd.read_csv('dlt-cw2-data/all_data_updated.csv')
    return (beehive_dataframe,)


@app.cell
def _(beehive_dataframe):
    beehive_dataframe
    return


@app.cell(disabled=True)
def _(
    BeeHiveDataset,
    DataLoader,
    WeightedRandomSampler,
    beehive_dataframe,
    mfcc_dict,
):
    beehive_dataset = BeeHiveDataset(mfcc_dict, beehive_dataframe)

    # Calculate weights for each wav segment based on the parent's status.
    weights = []
    for name in beehive_dataset.segment_names:
        parent = name.split('__')[0] + ".raw"
        status = beehive_dataframe.loc[beehive_dataframe['file name'] == parent, 'queen presence'].values[0]
        weights.append(10.0 if status == 1 else 1.0) # Give queenless 10x more weight

    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    train_loader = DataLoader(beehive_dataset, batch_size=32, sampler=sampler)
    return (train_loader,)


@app.cell(disabled=True)
def _(train_loader):
    # 1. Fetch one batch
    mfccs, envs, labels = next(iter(train_loader))

    # PyTorch CNNs expect a "channel" dimension for images. 
    # If your MFCCs are [Batch, 13_coeffs, Time], we need to add a channel: [Batch, 1, 13, Time]
    if mfccs.dim() == 3:
        mfccs = mfccs.unsqueeze(1) 

    print(f"MFCC Tensor Shape: {mfccs.shape}") # Expect: [Batch, 1, 13, TimeFrames]
    print(f"Env Tensor Shape:  {envs.shape}")  # Expect: [Batch, 2] (Temp, Humidity)
    print(f"Labels in Batch:   {labels}")      # Check that you see a mix of 0s and 1s!
    return


@app.cell(disabled=True)
def _(
    BeeCNN,
    BeeHiveDataset,
    DataLoader,
    GroupShuffleSplit,
    WeightedRandomSampler,
    confusion_matrix,
    nn,
    np,
    plt,
    sns,
    torch,
):
    def train_model(mfcc_dict, metadata_df):
        # 1. Group-based Split (Split by .raw filename)
        splitter = GroupShuffleSplit(test_size=0.2, n_splits=1, random_state=42)
        train_idx, test_idx = next(splitter.split(metadata_df, groups=metadata_df['file name']))

        train_meta = metadata_df.iloc[train_idx]
        test_meta = metadata_df.iloc[test_idx]

        # 2. Create Datasets
        # Filter dictionary to only include relevant segments for each split
        train_dict = {k: v for k, v in mfcc_dict.items() if (k.split('__')[0]+".raw") in train_meta['file name'].values}
        test_dict = {k: v for k, v in mfcc_dict.items() if (k.split('__')[0]+".raw") in test_meta['file name'].values}

        train_ds = BeeHiveDataset(train_dict, train_meta)
        test_ds = BeeHiveDataset(test_dict, test_meta)

        # 3. Handle Imbalance with Weighted Sampler
        labels = [int(train_meta.set_index('file name').loc[name.split('__')[0]+".raw"]['queen presence']) 
                  for name in train_ds.segment_names]
        class_sample_count = np.array([len(labels) - sum(labels), sum(labels)])
        weight = 1. / class_sample_count
        samples_weight = torch.from_numpy(np.array([weight[t] for t in labels])).double()
        sampler = WeightedRandomSampler(samples_weight, len(samples_weight))

        train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler)
        test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

        # 4. Training Loop
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = BeeCNN().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(10):
            model.train()
            for mfccs, envs, labels in train_loader:
                mfccs, envs, labels = mfccs.to(device), envs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(mfccs, envs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            print(f"Epoch {epoch+1} complete.")

        return model, test_loader, device

    # 5. Run Evaluation and Confusion Matrix
    def evaluate(model, test_loader, device):
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for mfccs, envs, labels in test_loader:
                mfccs, envs, labels = mfccs.to(device), envs.to(device), labels.to(device)
                outputs = model(mfccs, envs)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        cm = confusion_matrix(all_labels, all_preds)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['H', 'Q'], yticklabels=['H', 'Q'])
        plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.show()

    return evaluate, train_model


@app.cell
def _(beehive_dataframe, evaluate, mfcc_dict, train_model):
    # Execution
    model, test_loader, device = train_model(mfcc_dict, beehive_dataframe)
    evaluate(model, test_loader, device)
    return


@app.cell
def _(
    BeeCNN_v2,
    BeeHiveDataset,
    DataLoader,
    GroupShuffleSplit,
    WeightedRandomSampler,
    nn,
    np,
    torch,
):
    def run_experiment(mfcc_dict, df_env):
        # Split by parent file to avoid data leakage
        splitter = GroupShuffleSplit(test_size=0.2, n_splits=1, random_state=42)
        train_idx, test_idx = next(splitter.split(df_env, groups=df_env['file name']))

        train_meta = df_env.iloc[train_idx]
        test_meta = df_env.iloc[test_idx]

        # Filter dict for segments belonging to split
        train_dict = {k: v for k, v in mfcc_dict.items() if (k.split('__')[0]+".raw") in train_meta['file name'].values}
        test_dict = {k: v for k, v in mfcc_dict.items() if (k.split('__')[0]+".raw") in test_meta['file name'].values}

        train_ds = BeeHiveDataset(train_dict, train_meta)
        test_ds = BeeHiveDataset(test_dict, test_meta)

        # Balancing: Calculate weights based on 'queen presence'
        labels = [int(train_meta.set_index('file name').loc[name.split('__')[0]+".raw"]['queen presence']) for name in train_ds.segment_names]
        class_counts = np.bincount(labels) # [Count_0, Count_1]
        class_weights = 1. / class_counts
        sample_weights = torch.tensor([class_weights[l] for l in labels], dtype=torch.double)
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

        train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler)
        test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

        # Initialize Model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = BeeCNN_v2().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        # Training
        for epoch in range(15):
            model.train()
            total_loss = 0
            for mfccs, envs, target in train_loader:
                mfccs, envs, target = mfccs.to(device), envs.to(device), target.to(device)
                optimizer.zero_grad()
                output = model(mfccs, envs)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f}")

        # Final Evaluation
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for mfccs, envs, target in test_loader:
                mfccs, envs, target = mfccs.to(device), envs.to(device), target.to(device)
                output = model(mfccs, envs)
                all_preds.extend(torch.max(output, 1)[1].cpu().numpy())
                all_labels.extend(target.cpu().numpy())

        return all_labels, all_preds

    return (run_experiment,)


@app.cell
def _(classification_report, confusion_matrix, plt, sns):
    def generate_summary(y_true, y_pred):
        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                    xticklabels=['Queenless (0)', 'Healthy (1)'],
                    yticklabels=['Queenless (0)', 'Healthy (1)'])
        plt.title('Bee Hive Status Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.show()

        # Stats Summary
        report = classification_report(y_true, y_pred, target_names=['Queenless', 'Healthy'])
        print("\n--- FINAL MODEL STATS ---")
        print(report)

        # Calculate False Negative Rate (Critical for Bee Safety)
        # FN is Actual Queenless (0) but Predicted Healthy (1)
        fn = cm[0, 1] 
        total_q = cm[0, 0] + cm[0, 1]
        fnr = (fn / total_q) * 100
        print(f"Danger Metric (Missed Queenless Hives): {fnr:.2f}%")

    return (generate_summary,)


@app.cell
def _(beehive_dataframe, mfcc_dict, run_experiment):
    y_true, y_pred = run_experiment(mfcc_dict, beehive_dataframe)
    return y_pred, y_true


@app.cell
def _(generate_summary, y_pred, y_true):
    generate_summary(y_true, y_pred)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    --- FINAL MODEL STATS ---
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
