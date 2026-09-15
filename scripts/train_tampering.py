"""
TRUE UNSEEN-TAMPERING EXPERIMENT

Training:
    real
    text
    photo
    erase
    copy_paste

Completely unseen during training:
    recompression

The model is evaluated on:
1. Seen validation data
2. Unseen recompression data

IMPORTANT:
This experiment uses synthetic data only.
Results must not be presented as real-world performance.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

METADATA = (
    ROOT
    / "datasets"
    / "synthetic"
    / "metadata.csv"
)

OUTPUT_DIR = (
    ROOT
    / "models"
    / "tampering"
    / "unseen_recompression"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CHECKPOINT = (
    OUTPUT_DIR
    / "best_resnet18_unseen_recompression.pt"
)

SPLIT_FILE = (
    OUTPUT_DIR
    / "dataset_split.json"
)

METRICS_FILE = (
    OUTPUT_DIR
    / "metrics.json"
)

SEED = 42

IMAGE_SIZE = 224

BATCH_SIZE = 16

EPOCHS = 12

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)


# ============================================================
# DATASET
# ============================================================

class TamperingDataset(Dataset):

    def __init__(
        self,
        dataframe,
        transform,
    ):

        self.df = (
            dataframe
            .reset_index(drop=True)
        )

        self.transform = transform

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        path = (
            ROOT
            / row["image_path"]
        )

        image = (
            Image.open(path)
            .convert("RGB")
        )

        image = self.transform(
            image
        )

        label = (
            1
            if row["label"] == "tampered"
            else 0
        )

        return (
            image,
            torch.tensor(
                label,
                dtype=torch.long,
            ),
        )


# ============================================================
# IMAGE TRANSFORMS
# ============================================================

train_transform = transforms.Compose(
    [
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        transforms.RandomHorizontalFlip(
            p=0.5
        ),

        transforms.RandomRotation(
            5
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[
                0.485,
                0.456,
                0.406,
            ],

            std=[
                0.229,
                0.224,
                0.225,
            ],
        ),
    ]
)


eval_transform = transforms.Compose(
    [
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[
                0.485,
                0.456,
                0.406,
            ],

            std=[
                0.229,
                0.224,
                0.225,
            ],
        ),
    ]
)


# ============================================================
# MODEL
# ============================================================

def create_model():

    print(
        "Loading pretrained ResNet18..."
    )

    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        2,
    )

    return model.to(
        DEVICE
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
):

    return {
        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred,
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "confusion_matrix": (
            confusion_matrix(
                y_true,
                y_pred,
                labels=[
                    0,
                    1,
                ],
            ).tolist()
        ),
    }


# ============================================================
# EVALUATION FUNCTION
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
):

    model.eval()

    all_true = []

    all_pred = []

    for images, labels in loader:

        images = images.to(
            DEVICE
        )

        labels = labels.to(
            DEVICE
        )

        outputs = model(
            images
        )

        predictions = torch.argmax(
            outputs,
            dim=1,
        )

        all_true.extend(
            labels.cpu().numpy()
        )

        all_pred.extend(
            predictions.cpu().numpy()
        )

    return (
        all_true,
        all_pred,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 60)
    print(
        "TRUE UNSEEN-TAMPERING TRAINING"
    )
    print("=" * 60)

    print(
        f"Device: {DEVICE}"
    )

    # --------------------------------------------------------
    # Load metadata
    # --------------------------------------------------------

    df = pd.read_csv(
        METADATA
    )

    df["source_id"] = (
        df["source_id"]
        .astype(str)
    )

    print(
        f"Total images: {len(df)}"
    )

    print(
        f"Total sources: "
        f"{df['source_id'].nunique()}"
    )

    # --------------------------------------------------------
    # Check required categories
    # --------------------------------------------------------

    required = {
    "none",
    "text",
    "photo",
    "erase",
    "copy_paste",
    "recompression",
}
    available = set(
        df["tamper_type"]
        .unique()
    )

    missing = (
        required
        - available
    )

    if missing:

        raise RuntimeError(
            "Missing categories: "
            + str(missing)
        )

    # --------------------------------------------------------
    # TRUE UNSEEN CATEGORY
    # --------------------------------------------------------

    unseen_type = (
        "recompression"
    )

    seen_types = [
        "none",
        "text",
        "photo",
        "erase",
        "copy_paste",
    ]

    print()
    print(
        "UNSEEN TAMPERING TYPE:"
    )

    print(
        f"  {unseen_type}"
    )

    print()
    print(
        "SEEN TRAINING TYPES:"
    )

    for category in seen_types:

        print(
            f"  {category}"
        )

    # --------------------------------------------------------
    # Source-level split
    #
    # IMPORTANT:
    # We split sources, NOT individual images.
    # --------------------------------------------------------

    sources = sorted(
        df["source_id"]
        .unique()
    )

    random.shuffle(
        sources
    )

    train_sources = sources[
        :70
    ]

    validation_sources = sources[
        70:85
    ]

    test_sources = sources[
        85:100
    ]

    # --------------------------------------------------------
    # Training data
    #
    # Recompression is completely removed.
    # --------------------------------------------------------

    train_df = df[
        (
            df["source_id"]
            .isin(train_sources)
        )
        &
        (
            df["tamper_type"]
            .isin(seen_types)
        )
    ].copy()

    validation_df = df[
        (
            df["source_id"]
            .isin(validation_sources)
        )
        &
        (
            df["tamper_type"]
            .isin(seen_types)
        )
    ].copy()

    # --------------------------------------------------------
    # UNSEEN TEST
    #
    # ONLY recompression images.
    # --------------------------------------------------------

    unseen_test_df = df[
        (
            df["source_id"]
            .isin(test_sources)
        )
        &
        (
            df["tamper_type"]
            == unseen_type
        )
    ].copy()

    print()
    print(
        "=" * 60
    )

    print(
        "SOURCE-LEVEL SPLIT"
    )

    print(
        "-" * 40
    )

    print(
        f"Train sources       : "
        f"{len(train_sources)}"
    )

    print(
        f"Validation sources  : "
        f"{len(validation_sources)}"
    )

    print(
        f"Unseen test sources : "
        f"{len(test_sources)}"
    )

    print()
    print(
        f"Train images        : "
        f"{len(train_df)}"
    )

    print(
        f"Validation images   : "
        f"{len(validation_df)}"
    )

    print(
        f"Unseen test images  : "
        f"{len(unseen_test_df)}"
    )

    # --------------------------------------------------------
    # SAFETY CHECK
    # --------------------------------------------------------

    if unseen_type in set(
        train_df["tamper_type"]
    ):

        raise RuntimeError(
            "ERROR: unseen category "
            "leaked into training!"
        )

    if unseen_type in set(
        validation_df["tamper_type"]
    ):

        raise RuntimeError(
            "ERROR: unseen category "
            "leaked into validation!"
        )

    # --------------------------------------------------------
    # Save split information
    # --------------------------------------------------------

    split_info = {

        "experiment":
            "unseen_recompression",

        "unseen_type":
            unseen_type,

        "seen_training_types":
            seen_types,

        "train_sources":
            [
                str(x)
                for x in train_sources
            ],

        "validation_sources":
            [
                str(x)
                for x in validation_sources
            ],

        "test_sources":
            [
                str(x)
                for x in test_sources
            ],

        "train_images":
            len(train_df),

        "validation_images":
            len(validation_df),

        "unseen_test_images":
            len(unseen_test_df),

        "warning":
            (
                "Synthetic dataset only. "
                "Unseen test contains "
                "recompression, which was "
                "excluded from training "
                "and validation."
            ),
    }

    with SPLIT_FILE.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            split_info,
            f,
            indent=2,
        )

    # --------------------------------------------------------
    # Datasets
    # --------------------------------------------------------

    train_dataset = (
        TamperingDataset(
            train_df,
            train_transform,
        )
    )

    validation_dataset = (
        TamperingDataset(
            validation_df,
            eval_transform,
        )
    )

    unseen_dataset = (
        TamperingDataset(
            unseen_test_df,
            eval_transform,
        )
    )

    # --------------------------------------------------------
    # Data loaders
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    unseen_loader = DataLoader(
        unseen_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = create_model()

    # --------------------------------------------------------
    # Class weights
    # --------------------------------------------------------

    train_labels = (
        train_df["label"]
        .map(
            {
                "real": 0,
                "tampered": 1,
            }
        )
        .values
    )

    real_count = int(
        np.sum(
            train_labels == 0
        )
    )

    tampered_count = int(
        np.sum(
            train_labels == 1
        )
    )

    total = (
        real_count
        + tampered_count
    )

    class_weights = torch.tensor(
        [
            total
            / (2 * real_count),

            total
            / (2 * tampered_count),
        ],
        dtype=torch.float32,
        device=DEVICE,
    )

    print()
    print(
        "Training class counts:"
    )

    print(
        f"  Real     : {real_count}"
    )

    print(
        f"  Tampered : {tampered_count}"
    )

    print()
    print(
        "Class weights:"
    )

    print(
        class_weights
        .detach()
        .cpu()
        .numpy()
    )

    # --------------------------------------------------------
    # Loss + optimizer
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4,
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    best_f1 = -1.0

    print()
    print("=" * 60)
    print("TRAINING")
    print("=" * 60)

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        model.train()

        running_loss = 0.0

        train_true = []

        train_pred = []

        for images, labels in (
            train_loader
        ):

            images = images.to(
                DEVICE
            )

            labels = labels.to(
                DEVICE
            )

            optimizer.zero_grad()

            outputs = model(
                images
            )

            loss = criterion(
                outputs,
                labels,
            )

            loss.backward()

            optimizer.step()

            running_loss += (
                loss.item()
                * images.size(0)
            )

            predictions = (
                torch.argmax(
                    outputs,
                    dim=1,
                )
            )

            train_true.extend(
                labels.cpu().numpy()
            )

            train_pred.extend(
                predictions.cpu().numpy()
            )

        train_loss = (
            running_loss
            / len(train_dataset)
        )

        train_metrics = (
            calculate_metrics(
                train_true,
                train_pred,
            )
        )

        val_true, val_pred = (
            evaluate(
                model,
                validation_loader,
            )
        )

        val_metrics = (
            calculate_metrics(
                val_true,
                val_pred,
            )
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: "
            f"{train_loss:.4f} | "
            f"Train Acc: "
            f"{train_metrics['accuracy']:.4f} | "
            f"Val Acc: "
            f"{val_metrics['accuracy']:.4f} | "
            f"Val Bal Acc: "
            f"{val_metrics['balanced_accuracy']:.4f} | "
            f"Val F1: "
            f"{val_metrics['f1']:.4f}"
        )

        if (
            val_metrics["f1"]
            > best_f1
        ):

            best_f1 = (
                val_metrics["f1"]
            )

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "unseen_type":
                        unseen_type,

                    "seen_training_types":
                        seen_types,

                    "best_validation_f1":
                        best_f1,
                },
                CHECKPOINT,
            )

            print(
                "  -> Saved best model"
            )

    # --------------------------------------------------------
    # Load best model
    # --------------------------------------------------------

    print()
    print(
        "Loading best checkpoint..."
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    # --------------------------------------------------------
    # Seen validation evaluation
    # --------------------------------------------------------

    val_true, val_pred = (
        evaluate(
            model,
            validation_loader,
        )
    )

    validation_metrics = (
        calculate_metrics(
            val_true,
            val_pred,
        )
    )

    # --------------------------------------------------------
    # TRUE UNSEEN evaluation
    # --------------------------------------------------------

    unseen_true, unseen_pred = (
        evaluate(
            model,
            unseen_loader,
        )
    )

    unseen_metrics = (
        calculate_metrics(
            unseen_true,
            unseen_pred,
        )
    )

    # --------------------------------------------------------
    # Print validation results
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print(
        "SEEN VALIDATION RESULTS"
    )
    print("=" * 60)

    print(
        f"Accuracy          : "
        f"{validation_metrics['accuracy']:.4f}"
    )

    print(
        f"Balanced Accuracy : "
        f"{validation_metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"Precision         : "
        f"{validation_metrics['precision']:.4f}"
    )

    print(
        f"Recall            : "
        f"{validation_metrics['recall']:.4f}"
    )

    print(
        f"F1                : "
        f"{validation_metrics['f1']:.4f}"
    )

    # --------------------------------------------------------
    # Print unseen results
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print(
        "TRUE UNSEEN TEST RESULTS"
    )
    print("=" * 60)

    print(
        f"Unseen category   : "
        f"{unseen_type}"
    )

    print(
        f"Test images       : "
        f"{len(unseen_test_df)}"
    )

    print(
        f"Accuracy          : "
        f"{unseen_metrics['accuracy']:.4f}"
    )

    print(
        f"Balanced Accuracy : "
        f"{unseen_metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"Precision         : "
        f"{unseen_metrics['precision']:.4f}"
    )

    print(
        f"Recall            : "
        f"{unseen_metrics['recall']:.4f}"
    )

    print(
        f"F1                : "
        f"{unseen_metrics['f1']:.4f}"
    )

    print()
    print(
        "Confusion matrix:"
    )

    print(
        np.array(
            unseen_metrics[
                "confusion_matrix"
            ]
        )
    )

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    final_results = {

        "experiment":
            "true_unseen_tampering",

        "unseen_type":
            unseen_type,

        "seen_training_types":
            seen_types,

        "validation_metrics":
            validation_metrics,

        "unseen_test_metrics":
            unseen_metrics,

        "train_images":
            len(train_df),

        "validation_images":
            len(validation_df),

        "unseen_test_images":
            len(unseen_test_df),

        "warning":
            (
                "All results are from "
                "synthetic data. The "
                "recompression category "
                "was excluded from training "
                "and validation and used "
                "only for the unseen test."
            ),
    }

    with METRICS_FILE.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            final_results,
            f,
            indent=2,
        )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print(
        "UNSEEN EXPERIMENT COMPLETE"
    )
    print("=" * 60)

    print(
        f"Checkpoint:"
    )

    print(
        CHECKPOINT
    )

    print()
    print(
        f"Split information:"
    )

    print(
        SPLIT_FILE
    )

    print()
    print(
        f"Metrics:"
    )

    print(
        METRICS_FILE
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "The model NEVER saw recompression "
        "during training or validation."
    )

    print(
        "Therefore this is a genuine "
        "unseen-tampering experiment."
    )

    print(
        "Results are synthetic-data results "
        "and are not real-world performance."
    )


if __name__ == "__main__":
    main()