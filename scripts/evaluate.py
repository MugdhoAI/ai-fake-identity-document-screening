"""
Proper unseen-tampering evaluation.

The model was trained WITHOUT recompression.

Evaluation set:
    REAL documents
    +
    UNSEEN recompression documents

This gives a proper binary real-vs-unseen-tampered evaluation.

IMPORTANT:
Results are from synthetic data only.
"""

from __future__ import annotations

import json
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

METADATA_FILE = (
    ROOT
    / "datasets"
    / "synthetic"
    / "metadata.csv"
)

CHECKPOINT_FILE = (
    ROOT
    / "models"
    / "tampering"
    / "unseen_recompression"
    / "best_resnet18_unseen_recompression.pt"
)

SPLIT_FILE = (
    ROOT
    / "models"
    / "tampering"
    / "unseen_recompression"
    / "dataset_split.json"
)

OUTPUT_DIR = (
    ROOT
    / "models"
    / "tampering"
    / "unseen_recompression"
)

RESULTS_FILE = (
    OUTPUT_DIR
    / "proper_unseen_evaluation.json"
)

PREDICTIONS_FILE = (
    OUTPUT_DIR
    / "proper_unseen_predictions.csv"
)

IMAGE_SIZE = 224

BATCH_SIZE = 16

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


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

        image_path = (
            ROOT
            / row["image_path"]
        )

        image = (
            Image.open(image_path)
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
            str(row["source_id"]),
            str(row["tamper_type"]),
            str(row["image_path"]),
        )


# ============================================================
# TRANSFORM
# ============================================================

transform = transforms.Compose(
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
        "Loading ResNet18..."
    )

    model = models.resnet18(
        weights=None
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        2,
    )

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=DEVICE,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    model = model.to(
        DEVICE
    )

    model.eval()

    return model


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[
            0,
            1,
        ],
    )

    return {

        "accuracy":
            float(
                accuracy_score(
                    y_true,
                    y_pred,
                )
            ),

        "balanced_accuracy":
            float(
                balanced_accuracy_score(
                    y_true,
                    y_pred,
                )
            ),

        "precision":
            float(
                precision_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),

        "recall":
            float(
                recall_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),

        "f1":
            float(
                f1_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),

        "confusion_matrix":
            cm.tolist(),

    }


# ============================================================
# MAIN
# ============================================================

@torch.no_grad()
def main():

    print()

    print(
        "=" * 60
    )

    print(
        "PROPER UNSEEN-TAMPERING EVALUATION"
    )

    print(
        "=" * 60
    )

    print(
        f"Device: {DEVICE}"
    )

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    if not METADATA_FILE.exists():

        raise FileNotFoundError(
            f"Metadata not found:\n"
            f"{METADATA_FILE}"
        )

    if not CHECKPOINT_FILE.exists():

        raise FileNotFoundError(
            f"Checkpoint not found:\n"
            f"{CHECKPOINT_FILE}"
        )

    if not SPLIT_FILE.exists():

        raise FileNotFoundError(
            f"Split file not found:\n"
            f"{SPLIT_FILE}"
        )

    # --------------------------------------------------------
    # Load metadata
    # --------------------------------------------------------

    df = pd.read_csv(
        METADATA_FILE
    )

    df["source_id"] = (
        df["source_id"]
        .astype(str)
    )

    # --------------------------------------------------------
    # Load split information
    # --------------------------------------------------------

    with SPLIT_FILE.open(
        "r",
        encoding="utf-8",
    ) as f:

        split = json.load(f)

    test_sources = [
        str(x)
        for x in split[
            "test_sources"
        ]
    ]

    unseen_type = (
        split[
            "unseen_type"
        ]
    )

    # --------------------------------------------------------
    # REAL TEST IMAGES
    #
    # Same source IDs as unseen tampering test.
    # --------------------------------------------------------

    real_df = df[
        (
            df["source_id"]
            .isin(test_sources)
        )
        &
        (
            df["label"]
            == "real"
        )
    ].copy()

    # --------------------------------------------------------
    # UNSEEN TAMPERING TEST
    # --------------------------------------------------------

    unseen_df = df[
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

    # --------------------------------------------------------
    # Combine
    # --------------------------------------------------------

    evaluation_df = pd.concat(
        [
            real_df,
            unseen_df,
        ],
        ignore_index=True,
    )

    print()

    print(
        "EVALUATION DATASET"
    )

    print(
        "-" * 40
    )

    print(
        f"Real images:"
        f"       {len(real_df)}"
    )

    print(
        f"Unseen {unseen_type}:"
        f" {len(unseen_df)}"
    )

    print(
        f"Total:"
        f"             {len(evaluation_df)}"
    )

    # --------------------------------------------------------
    # Safety checks
    # --------------------------------------------------------

    if len(real_df) == 0:

        raise RuntimeError(
            "No real images found "
            "for the unseen test sources."
        )

    if len(unseen_df) == 0:

        raise RuntimeError(
            "No unseen tampering images found."
        )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = TamperingDataset(
        evaluation_df,
        transform,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = create_model()

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    all_true = []

    all_pred = []

    all_probability = []

    prediction_rows = []

    for (
        images,
        labels,
        source_ids,
        tamper_types,
        image_paths,
    ) in loader:

        images = images.to(
            DEVICE
        )

        outputs = model(
            images
        )

        probabilities = torch.softmax(
            outputs,
            dim=1,
        )

        predictions = torch.argmax(
            outputs,
            dim=1,
        )

        for i in range(
            len(labels)
        ):

            true_label = int(
                labels[i].item()
            )

            predicted_label = int(
                predictions[i].item()
            )

            tampered_probability = float(
                probabilities[
                    i,
                    1
                ].item()
            )

            all_true.append(
                true_label
            )

            all_pred.append(
                predicted_label
            )

            all_probability.append(
                tampered_probability
            )

            prediction_rows.append(
                {
                    "source_id":
                        source_ids[i],

                    "image_path":
                        image_paths[i],

                    "tamper_type":
                        tamper_types[i],

                    "actual_label":
                        (
                            "tampered"
                            if true_label == 1
                            else "real"
                        ),

                    "predicted_label":
                        (
                            "tampered"
                            if predicted_label == 1
                            else "real"
                        ),

                    "tampered_probability":
                        tampered_probability,
                }
            )

    # --------------------------------------------------------
    # Overall metrics
    # --------------------------------------------------------

    metrics = calculate_metrics(
        all_true,
        all_pred,
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print()

    print(
        "=" * 60
    )

    print(
        "PROPER UNSEEN TEST RESULTS"
    )

    print(
        "=" * 60
    )

    print(
        f"Unseen category   : "
        f"{unseen_type}"
    )

    print(
        f"Real images       : "
        f"{len(real_df)}"
    )

    print(
        f"Unseen tampered   : "
        f"{len(unseen_df)}"
    )

    print(
        f"Total images      : "
        f"{len(evaluation_df)}"
    )

    print()

    print(
        f"Accuracy          : "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Balanced Accuracy : "
        f"{metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"Precision         : "
        f"{metrics['precision']:.4f}"
    )

    print(
        f"Recall            : "
        f"{metrics['recall']:.4f}"
    )

    print(
        f"F1                : "
        f"{metrics['f1']:.4f}"
    )

    print()

    print(
        "Confusion matrix:"
    )

    print(
        "                  Predicted"
    )

    print(
        "                  Real  Tampered"
    )

    cm = np.array(
        metrics[
            "confusion_matrix"
        ]
    )

    print(
        f"Actual Real       "
        f"{cm[0][0]:5d}"
        f"{cm[0][1]:10d}"
    )

    print(
        f"Actual Tampered   "
        f"{cm[1][0]:5d}"
        f"{cm[1][1]:10d}"
    )

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    print()

    print(
        classification_report(
            all_true,
            all_pred,
            target_names=[
                "real",
                "tampered",
            ],
            zero_division=0,
        )
    )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    prediction_df = pd.DataFrame(
        prediction_rows
    )

    prediction_df.to_csv(
        PREDICTIONS_FILE,
        index=False,
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    results = {

        "experiment":
            "proper_unseen_recompression",

        "unseen_category":
            unseen_type,

        "test_sources":
            len(test_sources),

        "real_images":
            len(real_df),

        "unseen_tampered_images":
            len(unseen_df),

        "total_images":
            len(evaluation_df),

        "metrics":
            metrics,

        "warning":
            (
                "Synthetic-data experiment only. "
                "Recompression was excluded from "
                "training and validation."
            ),
    }

    with RESULTS_FILE.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            results,
            f,
            indent=2,
        )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print(
        "=" * 60
    )

    print(
        "EVALUATION COMPLETE"
    )

    print(
        "=" * 60
    )

    print(
        f"Results:"
    )

    print(
        RESULTS_FILE
    )

    print()

    print(
        f"Predictions:"
    )

    print(
        PREDICTIONS_FILE
    )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "Recompression was never used "
        "during training or validation."
    )

    print(
        "This is therefore a genuine "
        "unseen-tampering evaluation."
    )

    print(
        "Results are from synthetic data "
        "and are not real-world performance."
    )


if __name__ == "__main__":
    main()