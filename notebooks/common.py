import os
import gc
import time, hashlib, re, html
import math
import copy
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from torch.utils.data import Dataset, DataLoader, Subset
from tqdm.auto import tqdm

from transformers import (
    AutoTokenizer, AutoModel,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
    set_seed
)

from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.metrics import (
    accuracy_score, hamming_loss,
    precision_score, recall_score, f1_score,
    roc_auc_score, classification_report,
    multilabel_confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc
)
from iterstrat.ml_stratifiers import (
    MultilabelStratifiedShuffleSplit,
    MultilabelStratifiedKFold
)

SEED = 42
set_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

from IPython.display import display

# Transformer training settings
MODEL_CONFIGS = {
    "DeBERTa": "microsoft/deberta-v3-base",
    "RoBERTa": "FacebookAI/roberta-base",
    "XLNet": "xlnet/xlnet-base-cased"
}

MAX_LENGTH = 256
BATCH_SIZE = 4
EVAL_BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 4
LR_CANDIDATES = [2e-5, 3e-5]
TRIAL_EPOCHS = 1
FINAL_EXTRA_EPOCHS = 1
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
USE_FP16 = (device.type == "cuda")

print("Models:", MODEL_CONFIGS)
print("Max tokens per plot:", MAX_LENGTH)
print("Mixed precision:", USE_FP16)
EMBED_MAX_LENGTH=512
EMBED_STRIDE=64
EMBED_BATCH=16
CLASSICAL_C=[0.01,0.1,1]
# To reduce runtime only if necessary, use one LR candidate (less search):
# LR_CANDIDATES=[2e-5]
model_results={}
training_log=[]

class MoviePlotDataset(Dataset):
    """Tokenized movie plots with multi-hot genre labels."""
    def __init__(self, plot_texts, targets, tokenizer, max_length=MAX_LENGTH):
        self.encodings = tokenizer(
            list(plot_texts),
            truncation=True,
            max_length=max_length,
            padding=False
        )
        self.targets = np.asarray(targets, dtype=np.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        item = {
            key: self.encodings[key][index]
            for key in self.encodings.keys()
        }
        item["labels"] = self.targets[index]
        return item


def make_collate_fn(tokenizer):
    def collate_fn(features):
        labels_batch = torch.tensor(
            np.stack([feature["labels"] for feature in features]),
            dtype=torch.float32
        )
        input_features = [
            {key: value for key, value in feature.items() if key != "labels"}
            for feature in features
        ]
        batch = tokenizer.pad(
            input_features,
            padding=True,
            return_tensors="pt"
        )
        batch["labels"] = labels_batch
        return batch
    return collate_fn


def create_model(model_name, num_labels):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        problem_type="multi_label_classification"
    )

    model.config.problem_type = "multi_label_classification"
    model.config.use_cache = False

    if model.config.model_type == "xlnet":
        model.config.use_mems_train = False
        model.config.use_mems_eval = False

    if getattr(model, "supports_gradient_checkpointing", False):
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={
                    "use_reentrant": False
                }
            )
        except (TypeError, ValueError):
            model.gradient_checkpointing_disable()
    else:
        print("Gradient checkpointing not supported. Skipping.")

    return model.to(device)


def train_one_epoch(model, train_loader, learning_rate):
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY
    )

    updates_per_epoch = math.ceil(len(train_loader) / GRAD_ACCUM_STEPS)
    total_steps = max(1, updates_per_epoch)
    warmup_steps = int(WARMUP_RATIO * total_steps)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=(USE_FP16)
    )
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0

    progress = tqdm(train_loader, desc="Training", leave=False)
    for step, batch in enumerate(progress):
        labels_batch = batch.pop("labels").to(device)
        inputs = {key: value.to(device) for key, value in batch.items()}

        with torch.cuda.amp.autocast(enabled=USE_FP16):
            outputs = model(**inputs, labels=labels_batch)
            # Scale using the actual number of batches in this accumulation group.
            group_size=min(GRAD_ACCUM_STEPS,len(train_loader)-(step//GRAD_ACCUM_STEPS)*GRAD_ACCUM_STEPS)
            loss = outputs.loss / group_size

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss. Consider a lower LR or disable FP16.")
        scaler.scale(loss).backward()
        running_loss += loss.item() * group_size

        if ((step + 1) % GRAD_ACCUM_STEPS == 0) or ((step + 1) == len(train_loader)):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        progress.set_postfix(loss=f"{running_loss / (step + 1):.4f}")

    return running_loss / max(1, len(train_loader))


@torch.no_grad()
def predict_probabilities(model, data_loader):
    model.eval()
    all_probabilities = []

    for batch in tqdm(data_loader, desc="Predicting", leave=False):
        batch.pop("labels", None)
        inputs = {key: value.to(device) for key, value in batch.items()}

        with torch.cuda.amp.autocast(enabled=USE_FP16):
            logits = model(**inputs).logits

        probabilities = torch.sigmoid(logits.float()).cpu().numpy()
        all_probabilities.append(probabilities)

    return np.vstack(all_probabilities)


def make_loader(dataset, tokenizer, batch_size, shuffle=False):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=make_collate_fn(tokenizer),
        pin_memory=(device.type == "cuda")
    )


def tune_thresholds(y_true, probabilities, default=0.5, classical=False):
    """Choose one probability threshold per label using validation data."""
    thresholds = []

    for label_index in range(y_true.shape[1]):
        if classical:
            candidates=np.unique(np.r_[default,np.quantile(probabilities[:,label_index],np.linspace(0,1,51))])
        else:
            candidates=np.arange(0.20,0.71,0.05)
        scores = []
        for threshold in candidates:
            prediction = (probabilities[:, label_index] >= threshold).astype(int)
            score = f1_score(
                y_true[:, label_index],
                prediction,
                zero_division=0
            )
            scores.append(score)
        scores=np.asarray(scores)
        ties=np.flatnonzero(np.isclose(scores,scores.max(),rtol=0,atol=1e-12))
        best=ties[np.argmin(np.abs(candidates[ties]-default))]
        thresholds.append(float(candidates[best]))

    return np.asarray(thresholds)


def apply_thresholds(probabilities, thresholds):
    return (probabilities >= thresholds.reshape(1, -1)).astype(int)


def calculate_metrics(y_true, y_pred, y_prob):
    try:
        macro_auc = roc_auc_score(y_true, y_prob, average="macro")
        micro_auc = roc_auc_score(y_true, y_prob, average="micro")
    except ValueError:
        macro_auc, micro_auc = np.nan, np.nan

    return {
        "Hamming Accuracy": 1-hamming_loss(y_true,y_pred),
        "Exact Match": accuracy_score(y_true, y_pred),
        "Hamming Loss": hamming_loss(y_true, y_pred),
        "Macro Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Micro Precision": precision_score(y_true,y_pred,average="micro",zero_division=0),
        "Micro Recall": recall_score(y_true,y_pred,average="micro",zero_division=0),
        "Micro F1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "Micro AP": average_precision_score(y_true,y_prob,average="micro"),
        "Macro ROC-AUC": macro_auc,
        "Micro ROC-AUC": micro_auc
    }

def load_tokenizer(checkpoint):
    # SentencePiece slow tokenizers avoid fast conversion / protobuf version conflicts.
    use_fast=not any(x in checkpoint.lower() for x in ("deberta","xlnet"))
    return AutoTokenizer.from_pretrained(checkpoint,use_fast=use_fast)

CLASSIC_CONFIGS={
    "DistilBERT + Logistic Regression":(Pipeline([
        ("scaler",StandardScaler()),("classifier",OneVsRestClassifier(
            LogisticRegression(max_iter=1000,random_state=SEED)))]),"predict_proba",0.5),
    "DistilBERT + Linear SVC":(Pipeline([
        ("scaler",StandardScaler()),("classifier",OneVsRestClassifier(
            LinearSVC(max_iter=3000,random_state=SEED)))]),"decision_function",0.0)
}
CLASSIC_GRID={"classifier__estimator__C":CLASSICAL_C,
              "classifier__estimator__class_weight":[None,"balanced"]}

from pathlib import Path
import json
ROOT=Path(PROJECT_ROOT).resolve()
WORK=ROOT / ".run_artifacts"
WORK.mkdir(exist_ok=True)
SPLIT=WORK / "split.npz"

def require_gpu():
    if device.type != "cuda":
        raise RuntimeError("Enable a GPU runtime for embedding extraction or transformer training.")

def load_split():
    if not SPLIT.exists():
        raise FileNotFoundError("Run notebook 01 first, in the same project directory.")
    with np.load(SPLIT,allow_pickle=False) as d:
        result={k:d[k] for k in d.files}
    text_file=WORK / "split_text.json"
    text_bytes=text_file.read_bytes()
    result.update(json.loads(text_bytes))
    result["labels"]=result["labels"].tolist()
    result["mlb"]=MultiLabelBinarizer(classes=result["labels"])
    result["mlb"].fit([result["labels"]])
    result["run_dir"]=WORK / hashlib.sha256(SPLIT.read_bytes()+text_bytes).hexdigest()[:20]
    result["run_dir"].mkdir(exist_ok=True)
    return result

def save_result(slug, name, result, log, run_dir):
    # Save only evaluation artifacts, not model weights or executable serialized objects.
    arrays={k:result[k] for k in ("thresholds","test_probabilities","test_predictions")}
    np.savez_compressed(run_dir / (slug+".npz"),**arrays)
    meta={k:v for k,v in result.items() if k not in (*arrays,"estimator")}
    def convert(v):
        if isinstance(v,np.generic): return v.item()
        raise TypeError(type(v).__name__)
    (run_dir / (slug+".json")).write_text(json.dumps({"name":name,"result":meta,"log":log},default=convert),encoding="utf-8")

def load_result(slug,run_dir):
    path=run_dir / (slug+".json")
    if not path.exists(): raise FileNotFoundError("Complete the training notebook for "+slug)
    record=json.loads(path.read_text())
    with np.load(run_dir / (slug+".npz"),allow_pickle=False) as d:
        record["result"].update({k:d[k] for k in d.files})
    return record

def load_embeddings(run_dir):
    path=run_dir / "embeddings.npz"
    if not path.exists(): raise FileNotFoundError("Run notebook 02 first.")
    with np.load(path,allow_pickle=False) as d:
        return d["train"],d["val"],d["test"]
