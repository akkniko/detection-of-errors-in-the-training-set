from __future__ import annotations

import gc
import random
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_recall_curve, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

try:
    from cleanlab.rank import get_label_quality_scores
except ImportError:  
    get_label_quality_scores = None

from .models.resnet18 import ResNet18WithFeatures


EPS = 1e-12


class ImageTensorDataset(Dataset):
    def __init__(self, images: torch.Tensor, labels: torch.Tensor, dataset_name: str, augment: bool):
        self.images = images
        self.labels = labels
        self.augment = augment
        self.dataset_name = dataset_name.lower()

        if self.augment and self.dataset_name == "cifar10":
            self.transform = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
            ])

        elif self.augment and self.dataset_name == "fashionmnist":
            self.transform = transforms.RandomCrop(28, padding=2)
        
        else:
            self.transform = None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = self.images[index]

        if self.transform is not None:
            image = self.transform(image)

        return image, self.labels[index]


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(require_cuda: bool = True) -> torch.device:
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required, but torch.cuda.is_available() is False")
    
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _dataset_arrays(dataset_name: str, data_root: Path):
    name = dataset_name.lower()

    if name == "fashionmnist":
        train_ds = datasets.FashionMNIST(root=str(data_root), train=True, download=True)
        test_ds = datasets.FashionMNIST(root=str(data_root), train=False, download=True)
        mean = torch.tensor([0.2860]).view(1, 1, 1)
        std = torch.tensor([0.3530]).view(1, 1, 1)
        x_train = train_ds.data.unsqueeze(1).float() / 255.0
        x_test = test_ds.data.unsqueeze(1).float() / 255.0

    elif name == "cifar10":
        train_ds = datasets.CIFAR10(root=str(data_root), train=True, download=True)
        test_ds = datasets.CIFAR10(root=str(data_root), train=False, download=True)
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
        std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
        x_train = torch.as_tensor(np.asarray(train_ds.data).copy()).permute(0, 3, 1, 2).float() / 255.0
        x_test = torch.as_tensor(np.asarray(test_ds.data).copy()).permute(0, 3, 1, 2).float() / 255.0

    else:
        raise ValueError("dataset_name must be 'FashionMNIST' or 'CIFAR10'")

    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std
    y_train = torch.as_tensor(train_ds.targets, dtype=torch.long)
    y_test = torch.as_tensor(test_ds.targets, dtype=torch.long)

    return x_train, y_train, x_test, y_test


def _balanced_split_indices(
    labels: torch.Tensor,
    per_class: int,
    seed: int,
    excluded: Iterable[int] = (),
) -> np.ndarray:
    
    labels_np = labels.cpu().numpy()
    excluded_set = set(int(i) for i in excluded)
    rng = np.random.default_rng(seed)
    chosen = []

    for class_id in np.unique(labels_np):
        ids = np.flatnonzero(labels_np == class_id)

        if excluded_set:
            ids = np.asarray([i for i in ids if int(i) not in excluded_set], dtype=int)

        if len(ids) < per_class:
            raise ValueError(f"Not enough samples in class {class_id}: need {per_class}, have {len(ids)}")
        
        chosen.extend(rng.choice(ids, size=per_class, replace=False).tolist())
    rng.shuffle(chosen)
    return np.asarray(chosen, dtype=int)


def make_symmetric_noise(labels: torch.Tensor, rate: float, seed: int):
    if not 0.0 <= rate < 1.0:
        raise ValueError("noise_rate must be in [0, 1)")
    
    y = labels.cpu().numpy().astype(np.int64, copy=True)
    y_noisy = y.copy()
    rng = np.random.default_rng(seed)
    n_errors = int(round(len(y) * rate))
    bad_ids = rng.choice(len(y), size=n_errors, replace=False)
    new_labels = rng.integers(0, int(y.max()) + 1, size=n_errors)
    same = new_labels == y[bad_ids]

    while same.any():
        new_labels[same] = rng.integers(0, int(y.max()) + 1, size=int(same.sum()))
        same = new_labels == y[bad_ids]
    y_noisy[bad_ids] = new_labels
    mask = y_noisy != y

    return torch.as_tensor(y_noisy, dtype=torch.long), mask


def load_balanced_splits(
    dataset_name: str,
    data_root: Path,
    source_train_limit: int = 50_000,
    per_class_train: int = 500,
    per_class_val: int = 500,
    seed: int = 42,
):
    X_all, y_all, X_test, y_test = _dataset_arrays(dataset_name, data_root)

    if source_train_limit is not None and source_train_limit < len(y_all):
        rng = np.random.default_rng(seed)
        source_ids = rng.choice(len(y_all), size=source_train_limit, replace=False)
        source_ids = np.sort(source_ids)
        X_all, y_all = X_all[source_ids], y_all[source_ids]

    train_ids = _balanced_split_indices(y_all, per_class_train, seed + 1)
    val_ids = _balanced_split_indices(y_all, per_class_val, seed + 2, excluded=train_ids)

    return {
        "X_train": X_all[train_ids].contiguous(),
        "y_train_clean": y_all[train_ids].contiguous(),
        "X_val": X_all[val_ids].contiguous(),
        "y_val_clean": y_all[val_ids].contiguous(),
        "X_test": X_test.contiguous(),
        "y_test_clean": y_test.contiguous(),
        "train_ids_in_source": train_ids,
        "val_ids_in_source": val_ids,
    }


def softmax_np(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = np.asarray(z, dtype=np.float32)
    z = z - np.max(z, axis=axis, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=axis, keepdims=True)


def l2_normalize_rows(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + EPS)


def signed_entropy(probabilities: np.ndarray, labels: np.ndarray) -> np.ndarray:
    p = np.asarray(probabilities, dtype=np.float32)
    labels = np.asarray(labels, dtype=int)
    entropy = -(p * np.log(p + EPS)).sum(axis=-1)
    agreement = p.argmax(axis=-1) == labels[None, :]
    return np.where(agreement, entropy, -entropy)


def sei_score(probabilities: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return -signed_entropy(probabilities, labels).sum(axis=0)


def prototype_similarities_external(
    V_query: np.ndarray,
    V_reference: np.ndarray,
    y_reference: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Compute cos similarities onceБ temperature is applied afterwards"""
    epochs, n_query, _ = V_query.shape
    if V_reference.shape[0] != epochs or V_reference.shape[1] != len(y_reference):
        raise ValueError("Query/reference trajectories or reference labels have incompatible shapes")

    y_reference = np.asarray(y_reference, dtype=int)
    onehot = np.eye(num_classes, dtype=np.float32)[y_reference]
    counts = onehot.sum(axis=0)
    similarities_by_epoch = np.empty((epochs, n_query, num_classes), dtype=np.float32)

    for epoch in range(epochs):
        query_norm = l2_normalize_rows(np.asarray(V_query[epoch], dtype=np.float32))
        reference_norm = l2_normalize_rows(np.asarray(V_reference[epoch], dtype=np.float32))
        means = (onehot.T @ reference_norm) / np.maximum(counts, 1.0)[:, None]
        prototypes = l2_normalize_rows(means)
        similarities_by_epoch[epoch] = query_norm @ prototypes.T

    return similarities_by_epoch


def prototype_probs_external(
    V_query: np.ndarray,
    V_reference: np.ndarray,
    y_reference: np.ndarray,
    num_classes: int,
    tau: float,
) -> np.ndarray:
    
    """Per-epoch query probabilities from prototypes built only on reference samples"""
    if tau <= 0:
        raise ValueError("tau must be positive")
    similarities = prototype_similarities_external(
        V_query, V_reference, y_reference, num_classes
    )
    return softmax_np(similarities / tau)


def _predict_logits_features(model, X, device, batch_size):
    model.eval()
    all_logits, all_features = [], []

    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = X[start:start + batch_size].to(device, non_blocking=(device.type == "cuda"))
            logits, features = model(batch, return_features=True)
            all_logits.append(logits.detach().cpu().numpy())
            all_features.append(features.detach().cpu().numpy())

    return np.concatenate(all_logits), np.concatenate(all_features)


def _train_epoch(model, loader, optimizer, device):
    model.train()
    loss_fn = torch.nn.CrossEntropyLoss()

    for images, labels in loader:
        images = images.to(device, non_blocking=(device.type == "cuda"))
        labels = labels.to(device, non_blocking=(device.type == "cuda"))
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()


def train_classifier(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_eval: torch.Tensor,
    y_eval: torch.Tensor,
    dataset_name: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    device: torch.device,
):
    set_all_seeds(seed)
    model = ResNet18WithFeatures(in_channels=X_train.shape[1], num_classes=10).to(device)
    dataset = ImageTensorDataset(X_train, y_train, dataset_name, augment=True)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    for epoch in range(epochs):
        _train_epoch(model, loader, optimizer, device)
        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(f"ResNet-18: эпоха {epoch + 1}/{epochs}")

    logits, _ = _predict_logits_features(model, X_eval, device, batch_size)
    predictions = logits.argmax(axis=1)
    y_true = y_eval.cpu().numpy()
    metrics = {
        "Accuracy": float(accuracy_score(y_true, predictions)),
        "Balanced accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "Macro-F1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
    }
    del model, optimizer, loader, dataset
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    return metrics


def train_fold_trajectory(
    X_reference: torch.Tensor,
    y_reference: torch.Tensor,
    X_query: torch.Tensor,
    dataset_name: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    device: torch.device,
):
    """Train one fold model and keep query/reference trajectories in float16 CPU arrays"""
    set_all_seeds(seed)
    model = ResNet18WithFeatures(in_channels=X_reference.shape[1], num_classes=10).to(device)
    train_ds = ImageTensorDataset(X_reference, y_reference, dataset_name, augment=True)
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    query_logits_hist, query_features_hist = [], []
    reference_logits_hist, reference_features_hist = [], []

    for epoch in range(epochs):
        _train_epoch(model, loader, optimizer, device)
        q_logits, q_features = _predict_logits_features(model, X_query, device, batch_size)
        r_logits, r_features = _predict_logits_features(model, X_reference, device, batch_size)
        query_logits_hist.append(q_logits.astype(np.float16))
        query_features_hist.append(q_features.astype(np.float16))
        reference_logits_hist.append(r_logits.astype(np.float16))
        reference_features_hist.append(r_features.astype(np.float16))
        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(f"OOF ResNet-18: эпоха {epoch + 1}/{epochs}")

    result = {
        "query_logits": np.stack(query_logits_hist),
        "query_features": np.stack(query_features_hist),
        "reference_logits": np.stack(reference_logits_hist),
        "reference_features": np.stack(reference_features_hist),
    }
    del model, optimizer, loader, train_ds
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return result


def _best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Choose a binary decision threshold by maximizing F1 on validation data."""
    y = np.asarray(labels, dtype=bool)
    values = np.asarray(scores, dtype=float)
    precision, recall, thresholds = precision_recall_curve(y, values)
    if len(thresholds) == 0:
        return float(np.median(values))

    f1_values = 2.0 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + EPS)
    best_index = int(np.nanargmax(f1_values))
    return float(thresholds[best_index])


def _ranking_metrics(
    scores: np.ndarray,
    noise_mask: np.ndarray,
    method: str,
    f1_threshold: float,
):
    """Ranking metrics plus F1 at a threshold selected on a separate validation set."""
    y = np.asarray(noise_mask, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    k = max(1, int(y.sum()))
    top_ids = np.argsort(scores)[::-1][:k]
    predictions = scores >= f1_threshold
    return {
        "Метод": method,
        "N": int(len(y)),
        "Ошибочных меток": int(y.sum()),
        "Precision@K": float(y[top_ids].mean()),
        "F1": float(f1_score(y, predictions, zero_division=0)),
        "F1 threshold (validation)": float(f1_threshold),
        "Average Precision": float(average_precision_score(y, scores)),
        "ROC-AUC": float(roc_auc_score(y, scores)) if len(np.unique(y)) > 1 else float("nan"),
    }


def run_resnet18_sei_cleanlab_experiment(
    dataset_name: str,
    data_root: Path,
    output_dir: Path,
    noise_rate: float = 0.20,
    seed: int = 42,
    source_train_limit: int = 50_000,
    per_class_train: int = 500,
    per_class_val: int = 500,
    folds: int = 3,
    epochs: int = 100,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    require_cuda: bool = True,
    temperature_grid: Iterable[float] | None = None,
):
    """Run classifier checks and a shared-fold OOF comparison of SEI and Cleanlab."""
    if get_label_quality_scores is None:
        raise ImportError(
            "Для запуска сравнения нужен cleanlab. Установите его в активное окружение: "
            "python -m pip install cleanlab"
        )
    device = get_device(require_cuda=require_cuda)
    data_root = Path(data_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    name = "FashionMNIST" if dataset_name.lower() == "fashionmnist" else "CIFAR10"

    print(f"\n=== {name}: balanced ResNet-18 experiment ===")
    print(f"Device: {device}; noise={noise_rate:.0%}; seed={seed}; folds={folds}")

    data = load_balanced_splits(
        name, data_root, source_train_limit, per_class_train, per_class_val, seed
    )
    X_train = data["X_train"]
    y_train_clean = data["y_train_clean"]
    X_val = data["X_val"]
    y_val_clean = data["y_val_clean"]
    X_test = data["X_test"]
    y_test_clean = data["y_test_clean"]
    print(
        f"Train={len(y_train_clean)} (500/class), validation={len(y_val_clean)} "
        f"(500/class), test={len(y_test_clean)}"
    )

    y_train_noisy, train_noise_mask = make_symmetric_noise(
        y_train_clean, noise_rate, seed + 101
    )
    y_val_noisy, val_noise_mask = make_symmetric_noise(
        y_val_clean, noise_rate, seed + 202
    )

    quality_rows = []
    for label_mode, labels in (("clean", y_train_clean), ("noisy", y_train_noisy)):
        print(f"\nClassifier quality: train labels = {label_mode}")
        metrics = train_classifier(
            X_train, labels, X_test, y_test_clean, name, epochs, batch_size,
            learning_rate, seed + 301, device,
        )
        quality_rows.append({"Dataset": name, "Training labels": label_mode, **metrics})

    quality_df = pd.DataFrame(quality_rows)
    quality_path = output_dir / f"{name.lower()}_resnet18_classifier_quality_noise{noise_rate:.2f}_seed{seed}.csv"
    quality_df.to_csv(quality_path, index=False)
    print("\nКачество классификации на чистом test:")
    print(quality_df.round(4).to_string(index=False))

    #3-fold models: each point is scored by a model that did not train on it.
    y_train_noisy_np = y_train_noisy.numpy()
    y_val_noisy_np = y_val_noisy.numpy()
    train_mask_np = train_noise_mask.astype(bool)
    val_mask_np = val_noise_mask.astype(bool)
    num_classes = 10
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    # По умолчанию используется сетка из текущей версии проекта.
    # Одинаковая сетка применяется к tau прототипов и температуре T логитов.
    if temperature_grid is None:
        temperature_grid = sorted(set(
            [131072.0, 262144.0, 524288.0, 1048576.0,
             65536.0, 32768.0, 16384.0, 8192.0, 4096.0, 2048.0,
             1024.0, 512.0, 256.0, 128.0, 64.0, 32.0, 16.0, 8.0, 4.0]
            + [2.0 / (2 ** i) for i in range(8)]
        ))
    else:
        temperature_grid = sorted({float(value) for value in temperature_grid})
    if not temperature_grid or any(value <= 0 for value in temperature_grid):
        raise ValueError("temperature_grid must contain positive values")
    if 1.0 not in temperature_grid:
        raise ValueError("temperature_grid must include 1.0 to report the untempered Softmax baseline")
    tau_grid = temperature_grid
    embeddings = ("features", "logits")

    # Validation AP для каждой температуры по каждому OOF-фолду.
    temperature_ap_by_t: Dict[float, list] = {t: [] for t in temperature_grid}
    temperature_val_scores_by_t: Dict[float, list] = {t: [] for t in temperature_grid}
    temperature_oof_scores_by_t: Dict[float, np.ndarray] = {
        t: np.full(len(y_train_clean), np.nan, dtype=np.float32) for t in temperature_grid
    }

    val_ap_by_tau: Dict[str, Dict[float, list]] = {
        emb: {tau: [] for tau in tau_grid} for emb in embeddings
    }
    val_scores_by_tau: Dict[str, Dict[float, list]] = {
        emb: {tau: [] for tau in tau_grid} for emb in embeddings
    }
    oof_scores_by_tau: Dict[str, Dict[float, np.ndarray]] = {
        emb: {tau: np.full(len(y_train_clean), np.nan, dtype=np.float32) for tau in tau_grid}
        for emb in embeddings
    }

    cleanlab_val_scores_by_fold = []
    oof_cleanlab_scores = np.full(len(y_train_clean), np.nan, dtype=np.float32)

    for fold_id, (fit_ids, heldout_ids) in enumerate(
        splitter.split(np.zeros(len(y_train_noisy_np)), y_train_noisy_np), start=1
    ):
        print(f"\n--- Shared OOF fold {fold_id}/{folds} ---")
        X_fold_fit = X_train[fit_ids]
        y_fold_fit = y_train_noisy[fit_ids]
        X_fold_heldout = X_train[heldout_ids]
        y_fold_heldout = y_train_noisy_np[heldout_ids]
        X_query = torch.cat([X_fold_heldout, X_val], dim=0)
        n_heldout = len(heldout_ids)

        trajectory = train_fold_trajectory(
            X_fold_fit, y_fold_fit, X_query, name, epochs, batch_size,
            learning_rate, seed + 1000 + fold_id, device,
        )
        q_logits = trajectory["query_logits"]

        q_logits_float = q_logits.astype(np.float32)

        # Temperature-scaled SEI directly from logits, without prototypes:
        # p = softmax(logits / T). T=1 is the original untempered baseline.
        for temperature in temperature_grid:
            probabilities = softmax_np(q_logits_float / temperature)
            heldout_scores = sei_score(probabilities[:, :n_heldout], y_fold_heldout)
            val_scores = sei_score(probabilities[:, n_heldout:], y_val_noisy_np)
            temperature_oof_scores_by_t[temperature][heldout_ids] = heldout_scores
            temperature_val_scores_by_t[temperature].append(val_scores)
            temperature_ap_by_t[temperature].append(
                float(average_precision_score(val_mask_np, val_scores))
            )

        # Cleanlab: final-epoch OOF probabilities and observed noisy labels.
        fold_oof_probabilities = softmax_np(q_logits_float[-1, :n_heldout])
        fold_quality = get_label_quality_scores(
            labels=y_fold_heldout,
            pred_probs=fold_oof_probabilities,
        )
        oof_cleanlab_scores[heldout_ids] = 1.0 - np.asarray(fold_quality, dtype=np.float32)

        val_probabilities = softmax_np(q_logits_float[-1, n_heldout:])
        val_quality = get_label_quality_scores(
            labels=y_val_noisy_np,
            pred_probs=val_probabilities,
        )
        cleanlab_val_scores_by_fold.append(1.0 - np.asarray(val_quality, dtype=np.float32))

        for emb in embeddings:
            query_vectors = trajectory[f"query_{emb}"]
            reference_vectors = trajectory[f"reference_{emb}"]
            similarities = prototype_similarities_external(
                query_vectors, reference_vectors, y_fold_fit.numpy(), num_classes
            )
            for tau in tau_grid:
                probabilities = softmax_np(similarities / tau)
                heldout_scores = sei_score(
                    probabilities[:, :n_heldout], y_fold_heldout
                )
                val_scores = sei_score(
                    probabilities[:, n_heldout:], y_val_noisy_np
                )
                oof_scores_by_tau[emb][tau][heldout_ids] = heldout_scores
                val_scores_by_tau[emb][tau].append(val_scores)
                val_ap = average_precision_score(val_mask_np, val_scores)
                val_ap_by_tau[emb][tau].append(float(val_ap))
            del similarities

        del trajectory, q_logits, X_query, X_fold_fit, X_fold_heldout
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    if any(np.isnan(scores).any() for scores in temperature_oof_scores_by_t.values()):
        raise RuntimeError("Temperature-scaled OOF predictions are incomplete")
    if np.isnan(oof_cleanlab_scores).any():
        raise RuntimeError("Cleanlab OOF predictions are incomplete")
    if any(np.isnan(scores).any() for emb in embeddings for scores in oof_scores_by_tau[emb].values()):
        raise RuntimeError("Prototype OOF predictions are incomplete")

    def _mean_fold_scores(fold_scores):
        return np.mean(np.stack(fold_scores, axis=0), axis=0)

    # Select T for the no-prototype Softmax baseline by mean validation AP.
    temperature_mean_aps = {
        t: float(np.mean(temperature_ap_by_t[t])) for t in temperature_grid
    }
    best_temperature = max(temperature_mean_aps, key=temperature_mean_aps.get)
    # Keep T=1 as the original Softmax baseline.
    if 1.0 not in temperature_grid:
        raise RuntimeError("Temperature grid must include T=1 for the original Softmax baseline")
    baseline_t1_scores = temperature_oof_scores_by_t[1.0]
    baseline_t1_val_scores = _mean_fold_scores(temperature_val_scores_by_t[1.0])
    baseline_t1_threshold = _best_f1_threshold(val_mask_np, baseline_t1_val_scores)

    selected_temperature_scores = temperature_oof_scores_by_t[best_temperature]
    selected_temperature_val_scores = _mean_fold_scores(
        temperature_val_scores_by_t[best_temperature]
    )
    selected_temperature_threshold = _best_f1_threshold(
        val_mask_np, selected_temperature_val_scores
    )

    cleanlab_val_scores = _mean_fold_scores(cleanlab_val_scores_by_fold)
    cleanlab_threshold = _best_f1_threshold(val_mask_np, cleanlab_val_scores)

    selected_tau = {}
    result_rows = [
        _ranking_metrics(
            baseline_t1_scores, train_mask_np,
            "SEI (Softmax logits, T=1)", baseline_t1_threshold,
        ),
        _ranking_metrics(
            selected_temperature_scores, train_mask_np,
            f"SEI (Softmax logits, tuned T={best_temperature:g})",
            selected_temperature_threshold,
        ),
        _ranking_metrics(
            oof_cleanlab_scores, train_mask_np, "Cleanlab", cleanlab_threshold,
        ),
    ]

    # Summaries for every temperature: empirical E[Validation AP] and variance
    # are estimated from the AP values obtained on the individual OOF folds.
    temperature_rows = []
    temperature_optima_rows = []

    tuning_groups = {
        "SEI (Softmax logits)": temperature_ap_by_t,
        "SEI prototypes [features]": val_ap_by_tau["features"],
        "SEI prototypes [logits]": val_ap_by_tau["logits"],
    }

    for method_name, fold_ap_by_temperature in tuning_groups.items():
        mean_ap_by_temperature = {
            t: float(np.mean(fold_ap_by_temperature[t])) for t in temperature_grid
        }
        selected_t = max(mean_ap_by_temperature, key=mean_ap_by_temperature.get)
        per_fold_best_temperatures = [
            max(temperature_grid, key=lambda t: fold_ap_by_temperature[t][fold_index])
            for fold_index in range(folds)
        ]

        for t in temperature_grid:
            fold_values = np.asarray(fold_ap_by_temperature[t], dtype=float)
            row = {
                "Dataset": name,
                "Method": method_name,
                "Temperature": float(t),
                "Expected validation AP (mean across folds)": float(np.mean(fold_values)),
                "Validation AP variance across folds": float(np.var(fold_values, ddof=1)) if len(fold_values) > 1 else 0.0,
                "Validation AP std across folds": float(np.std(fold_values, ddof=1)) if len(fold_values) > 1 else 0.0,
            }
            for fold_index, value in enumerate(fold_values, start=1):
                row[f"Fold {fold_index} AP"] = float(value)
            temperature_rows.append(row)

        selected_fold_aps = np.asarray(fold_ap_by_temperature[selected_t], dtype=float)
        best_t_values = np.asarray(per_fold_best_temperatures, dtype=float)
        temperature_optima_rows.append({
            "Dataset": name,
            "Method": method_name,
            "Selected temperature (max mean AP)": float(selected_t),
            "Best temperature per fold": "; ".join(f"{v:g}" for v in per_fold_best_temperatures),
            "Expected best temperature across folds": float(np.mean(best_t_values)),
            "Variance of best temperature across folds": float(np.var(best_t_values, ddof=1)) if len(best_t_values) > 1 else 0.0,
            "Geometric mean of best temperature": float(np.exp(np.mean(np.log(best_t_values)))),
            "Expected validation AP at selected temperature": float(np.mean(selected_fold_aps)),
            "Validation AP variance at selected temperature": float(np.var(selected_fold_aps, ddof=1)) if len(selected_fold_aps) > 1 else 0.0,
            "Selected temperature is at grid boundary": bool(selected_t in (temperature_grid[0], temperature_grid[-1])),
        })

    temperature_summary_df = pd.DataFrame(temperature_rows)
    temperature_optima_df = pd.DataFrame(temperature_optima_rows)

    tuning_rows = []
    for emb in embeddings:
        mean_aps = {tau: float(np.mean(val_ap_by_tau[emb][tau])) for tau in tau_grid}
        best_tau = max(mean_aps, key=mean_aps.get)
        selected_tau[emb] = best_tau
        selected_scores = oof_scores_by_tau[emb][best_tau]
        selected_val_scores = _mean_fold_scores(val_scores_by_tau[emb][best_tau])
        selected_threshold = _best_f1_threshold(val_mask_np, selected_val_scores)
        result_rows.append(
            _ranking_metrics(
                selected_scores, train_mask_np,
                f"SEI prototypes [{emb}] (tau={best_tau:g})",
                selected_threshold,
            )
        )
        print(f"Selected tau for {emb}: {best_tau} (validation AP={mean_aps[best_tau]:.4f})")
        for tau in tau_grid:
            tuning_rows.append({
                "Dataset": name,
                "Embedding": emb,
                "tau": tau,
                "Validation AP mean across folds": mean_aps[tau],
                "Validation AP variance across folds": float(np.var(val_ap_by_tau[emb][tau], ddof=1)) if len(val_ap_by_tau[emb][tau]) > 1 else 0.0,
            })

    results_df = pd.DataFrame(result_rows).sort_values("Average Precision", ascending=False)
    tau_tuning_df = pd.DataFrame(tuning_rows)

    # The validation score for a held-out validation object is averaged over
    # the three independently trained fold models before selecting F1 threshold.
    # The temperature plot shows expected AP (mean over folds) with +/- one SD.
    import matplotlib.pyplot as plt

    plot_path = output_dir / f"{name.lower()}_resnet18_temperature_analysis_noise{noise_rate:.2f}_seed{seed}.png"
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_specs = [
        ("SEI (Softmax logits)", temperature_ap_by_t, best_temperature),
        ("SEI prototypes [features]", val_ap_by_tau["features"], selected_tau["features"]),
        ("SEI prototypes [logits]", val_ap_by_tau["logits"], selected_tau["logits"]),
    ]
    for label, grouped_values, selected_value in plot_specs:
        xs = np.asarray(temperature_grid, dtype=float)
        means = np.asarray([np.mean(grouped_values[t]) for t in temperature_grid], dtype=float)
        stds = np.asarray([
            np.std(grouped_values[t], ddof=1) if len(grouped_values[t]) > 1 else 0.0
            for t in temperature_grid
        ], dtype=float)
        order = np.argsort(xs)
        xs, means, stds = xs[order], means[order], stds[order]
        ax.plot(xs, means, marker="o", markersize=3, label=label)
        ax.fill_between(xs, means - stds, means + stds, alpha=0.15)
        ax.axvline(selected_value, linestyle="--", alpha=0.25)
    ax.set_xscale("log")
    ax.set_xlabel("Temperature T / prototype tau (log scale)")
    ax.set_ylabel("Validation Average Precision")
    ax.set_title(f"Temperature analysis: {name}, noise={noise_rate:.0%}")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    temperature_path = output_dir / f"{name.lower()}_resnet18_temperature_tuning_noise{noise_rate:.2f}_seed{seed}.csv"
    temperature_optima_path = output_dir / f"{name.lower()}_resnet18_temperature_optima_noise{noise_rate:.2f}_seed{seed}.csv"
    tau_path = output_dir / f"{name.lower()}_resnet18_tau_tuning_noise{noise_rate:.2f}_seed{seed}.csv"
    temperature_summary_df.to_csv(temperature_path, index=False)
    temperature_optima_df.to_csv(temperature_optima_path, index=False)
    tau_tuning_df.to_csv(tau_path, index=False)

    print("\nТемпературный анализ (E[AP] и Var(AP) по фолдам):")
    print(temperature_optima_df.round(6).to_string(index=False))
    print("\nOOF-сравнение SEI и Cleanlab на одних и тех же 5 000 объектах:")
    print(results_df.round(4).to_string(index=False))

    results_path = output_dir / f"{name.lower()}_resnet18_sei_cleanlab_noise{noise_rate:.2f}_seed{seed}.csv"
    results_df.to_csv(results_path, index=False)

    return {
        "dataset": name,
        "classifier_quality": quality_df,
        "detection_results": results_df,
        "tau_tuning": tau_tuning_df,
        "temperature_analysis": temperature_summary_df,
        "temperature_optima": temperature_optima_df,
        "selected_tau": selected_tau,
        "selected_temperature": best_temperature,
        "train_noise_mask": train_mask_np,
        "val_noise_mask": val_mask_np,
        "paths": {
            "classifier_quality": quality_path,
            "detection_results": results_path,
            "tau_tuning": tau_path,
            "temperature_analysis": temperature_path,
            "temperature_optima": temperature_optima_path,
            "temperature_plot": plot_path,
        },
    }
