# backend/model_training.py
import os
import random
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, accuracy_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# -----------------------
# Defaults (override via CLI)
# -----------------------
DEFAULT_DATA_PATH = "../tasks_dataset.csv"
DEFAULT_OUT_DIR = "./models"
DEFAULT_VECT_NAME = "tfidf_vectorizer.joblib"
DEFAULT_SCALER_NAME = "scaler.joblib"
DEFAULT_LABEL_NAME = "label_encoder.joblib"
DEFAULT_MODEL_NAME = "classifier_checkpoint.pth"

SEED = 42
RANDOM_STATE = 42

# -----------------------
# Utilities
# -----------------------
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# -----------------------
# Dataset class that handles sparse TF-IDF per-row
# -----------------------
class TaskDataset(Dataset):
    def __init__(self, X_text_sparse, X_num, y):
        """
        X_text_sparse: scipy sparse matrix (TF-IDF)
        X_num: numpy array (num features)
        y: numpy array (labels)
        """
        self.X_text = X_text_sparse
        self.X_num = np.asarray(X_num, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        # get sparse row and convert to dense array (only one row)
        text_row = self.X_text.getrow(idx).toarray().reshape(-1).astype(np.float32)
        num_row = self.X_num[idx]
        features = np.concatenate([text_row, num_row], axis=0)
        return torch.from_numpy(features), torch.tensor(self.y[idx], dtype=torch.long)

# -----------------------
# Simple MLP
# -----------------------
class SimpleClassifier(nn.Module):
    def __init__(self, input_dim, hidden=256, nclass=5, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, max(32, hidden // 2)),
            nn.ReLU(),
            nn.Linear(max(32, hidden // 2), nclass)
        )

    def forward(self, x):
        return self.net(x)

# -----------------------
# Data preparation
# -----------------------
def prepare_data(data_path, tfidf_max_features=500):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"{data_path} not found. Generate dataset or pass correct path.")
    df = pd.read_csv(data_path)
    # Use 'description' if present, otherwise try 'raw_text' or 'extracted_description'
    if 'description' in df.columns:
        text_col = 'description'
    elif 'raw_text' in df.columns:
        text_col = 'raw_text'
    elif 'extracted_description' in df.columns:
        text_col = 'extracted_description'
    else:
        raise ValueError("No text column found (expected 'description' or 'raw_text').")

    df[text_col] = df[text_col].fillna("")

    # Label encoding
    le = LabelEncoder()
    if 'label' not in df.columns and 'dl_label' in df.columns:
        label_col = 'dl_label'
    elif 'label' in df.columns:
        label_col = 'label'
    else:
        raise ValueError("No label column found (expected 'label' or 'dl_label').")

    y = le.fit_transform(df[label_col].astype(str))
    joblib.dump(le, DEFAULT_LABEL_NAME)

    # Numeric features
    # prefer duration column names
    if 'duration_mins' in df.columns:
        dur_col = 'duration_mins'
    elif 'extracted_duration_mins' in df.columns:
        dur_col = 'extracted_duration_mins'
    else:
        # fallback to zeros
        df['duration_mins'] = 30
        dur_col = 'duration_mins'

    # priority encoding
    pr_map = {"Low": 0, "Medium": 1, "High": 2}
    if 'priority' in df.columns:
        df['priority_enc'] = df['priority'].map(pr_map).fillna(1)
    else:
        df['priority_enc'] = 1

    num_feats = df[[dur_col, 'priority_enc']].values.astype(np.float32)
    scaler = StandardScaler()
    num_feats = scaler.fit_transform(num_feats)
    joblib.dump(scaler, DEFAULT_SCALER_NAME)

    # TF-IDF
    tfidf = TfidfVectorizer(max_features=tfidf_max_features)
    X_text = tfidf.fit_transform(df[text_col].astype(str))
    joblib.dump(tfidf, DEFAULT_VECT_NAME)

    # Train/val split (stratify)
    X_train_t, X_val_t, y_train, y_val, X_train_n, X_val_n = train_test_split(
        X_text, y, num_feats, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    return (X_train_t, X_val_t, X_train_n, X_val_n, y_train, y_val, tfidf, scaler, le)

# -----------------------
# Training loop with improvements
# -----------------------
def train(data_path=DEFAULT_DATA_PATH, epochs=12, batch_size=32, lr=1e-3, hidden=256, out_dir=DEFAULT_OUT_DIR, seed=SEED):
    set_seed(seed)
    (X_train_t, X_val_t, X_train_n, X_val_n,
     y_train, y_val, tfidf, scaler, le) = prepare_data(data_path)

    input_dim = X_train_t.shape[1] + X_train_n.shape[1]
    nclass = len(le.classes_)
    print(f"Input dim: {input_dim}, classes: {nclass}, training samples: {len(y_train)}")

    # Create datasets & loaders
    train_ds = TaskDataset(X_train_t, X_train_n, y_train)
    val_ds = TaskDataset(X_val_t, X_val_n, y_val)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = 4 if torch.cuda.is_available() else 0
    pin_memory = True if torch.cuda.is_available() else False

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

    model = SimpleClassifier(input_dim=input_dim, hidden=hidden, nclass=nclass).to(device)

    # class weights to address imbalance
    class_counts = np.bincount(y_train)
    class_weights = torch.tensor((1.0 / (class_counts + 1e-8)) * (class_counts.sum() / class_counts.size), dtype=torch.float32).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)

    best_val_acc = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        preds_all = []
        trues_all = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            out = model(xb)
            loss = loss_fn(out, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
            total_loss += loss.item() * xb.size(0)
            preds_all.append(out.argmax(dim=1).cpu().numpy())
            trues_all.append(yb.cpu().numpy())

        scheduler.step()

        train_preds = np.concatenate(preds_all)
        train_trues = np.concatenate(trues_all)
        train_acc = accuracy_score(train_trues, train_preds)

        # Validation
        model.eval()
        val_preds = []
        val_trues = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                out = model(xb)
                val_preds.append(out.argmax(dim=1).cpu().numpy())
                val_trues.append(yb.cpu().numpy())

        val_preds = np.concatenate(val_preds)
        val_trues = np.concatenate(val_trues)
        val_acc = accuracy_score(val_trues, val_preds)
        print(f"Epoch {ep}/{epochs} | Train Loss: {total_loss/len(train_loader.dataset):.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

        # Print classification report for the last epoch
        if ep == epochs or val_acc > best_val_acc:
            report = classification_report(val_trues, val_preds, target_names=le.classes_, zero_division=0)
            print("Validation classification report:\n", report)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            out_path = Path(out_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            ckpt = {
                "state_dict": model.state_dict(),
                "input_dim": input_dim,
                "nclass": nclass,
                "hidden": hidden,
                "tfidf_path": DEFAULT_VECT_NAME,
                "scaler_path": DEFAULT_SCALER_NAME,
                "label_encoder_path": DEFAULT_LABEL_NAME,
                "classes": list(le.classes_),
                "seed": seed
            }
            torch.save(ckpt, str(out_path / DEFAULT_MODEL_NAME))
            # save vectorizer/scaler/label encoder as well (already saved in prepare_data)
            print(f"Saved checkpoint to {out_path / DEFAULT_MODEL_NAME}")

    print("Training finished. Best val acc:", best_val_acc)
    return

# -----------------------
# CLI
# -----------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    train(data_path=args.data, epochs=args.epochs, batch_size=args.batch, lr=args.lr, hidden=args.hidden, out_dir=args.out_dir, seed=args.seed)
