from pathlib import Path
import csv
import json
import random
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

METADATA_FILE = (
    ROOT
    / "datasets"
    / "identity"
    / "metadata.csv"
)

IMAGES_DIR = (
    ROOT
    / "datasets"
    / "identity"
    / "images"
)

OUTPUT_DIR = (
    ROOT
    / "models"
    / "identity"
)

CHECKPOINT_FILE = (
    OUTPUT_DIR
    / "best_resnet18_identity.pt"
)

METRICS_FILE = (
    OUTPUT_DIR
    / "identity_metrics.json"
)

SPLIT_FILE = (
    OUTPUT_DIR
    / "identity_dataset_split.json"
)

PREDICTIONS_FILE = (
    OUTPUT_DIR
    / "identity_test_predictions.csv"
)

SEED = 42

IMAGE_SIZE = 224

BATCH_SIZE = 8

EPOCHS = 15

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

TRAIN_RATIO = 0.70

VAL_RATIO = 0.15

TEST_RATIO = 0.15

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=SEED):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# DATASET
# ============================================================

class IdentityDataset(Dataset):

    def __init__(
        self,
        rows,
        transform=None,
    ):

        self.rows = rows

        self.transform = transform

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]

        image_path = ROOT / Path(
            row["image_path"]
        )

        image = cv2.imread(
            str(image_path)
        )

        if image is None:

            raise RuntimeError(
                f"Could not read image: {image_path}"
            )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(image)

        if self.transform is not None:

            image = self.transform(image)

        # Binary classification:
        #
        # match    -> 0
        # mismatch -> 1
        #
        label = 0 if row["label"] == "match" else 1

        return (
            image,
            torch.tensor(label, dtype=torch.long),
            row["identity_id"],
            row["image_path"],
            row["label"],
        )


# ============================================================
# TRANSFORMS
# ============================================================

TRAIN_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        transforms.RandomHorizontalFlip(
            p=0.5
        ),

        transforms.ColorJitter(
            brightness=0.10,
            contrast=0.10,
            saturation=0.05,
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


EVAL_TRANSFORM = transforms.Compose(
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
# LOAD METADATA
# ============================================================

def load_metadata():

    if not METADATA_FILE.exists():

        raise FileNotFoundError(
            f"Metadata file not found:\n"
            f"{METADATA_FILE}"
        )

    with METADATA_FILE.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:

        rows = list(
            csv.DictReader(f)
        )

    if not rows:

        raise RuntimeError(
            "metadata.csv is empty."
        )

    return rows


# ============================================================
# VALIDATE DATASET
# ============================================================

def validate_dataset(rows):

    identities = defaultdict(list)

    for row in rows:

        identities[
            row["identity_id"]
        ].append(row)

    print()
    print("=" * 60)
    print("DATASET VALIDATION")
    print("=" * 60)

    print(
        f"Metadata records : {len(rows)}"
    )

    print(
        f"Unique identities : {len(identities)}"
    )

    problems = []

    for identity_id, identity_rows in identities.items():

        labels = sorted(
            row["label"]
            for row in identity_rows
        )

        expected = [
            "match",
            "mismatch",
            "reference",
        ]

        if labels != expected:

            problems.append(
                (
                    identity_id,
                    labels
                )
            )

        for row in identity_rows:

            image_path = (
                ROOT
                / Path(row["image_path"])
            )

            if not image_path.exists():

                raise FileNotFoundError(
                    f"Missing image:\n{image_path}"
                )

    if problems:

        print()
        print(
            "WARNING: Invalid identity structures found:"
        )

        for identity_id, labels in problems[:20]:

            print(
                f"{identity_id}: {labels}"
            )

        raise RuntimeError(
            "Identity dataset structure is invalid."
        )

    print(
        "Identity structure : VALID"
    )

    print(
        "All referenced images : EXIST"
    )

    print("=" * 60)


# ============================================================
# IDENTITY-LEVEL SPLIT
# ============================================================

def create_identity_split(rows):

    identities = sorted(
        {
            row["identity_id"]
            for row in rows
        }
    )

    random.shuffle(identities)

    total = len(identities)

    train_count = int(
        total * TRAIN_RATIO
    )

    val_count = int(
        total * VAL_RATIO
    )

    train_ids = identities[
        :train_count
    ]

    val_ids = identities[
        train_count:
        train_count + val_count
    ]

    test_ids = identities[
        train_count + val_count:
    ]

    train_set = set(train_ids)
    val_set = set(val_ids)
    test_set = set(test_ids)

    train_rows = []
    val_rows = []
    test_rows = []

    for row in rows:

        identity_id = row[
            "identity_id"
        ]

        if identity_id in train_set:

            train_rows.append(row)

        elif identity_id in val_set:

            val_rows.append(row)

        elif identity_id in test_set:

            test_rows.append(row)

        else:

            raise RuntimeError(
                f"Identity was not assigned: "
                f"{identity_id}"
            )

    return (
        train_ids,
        val_ids,
        test_ids,
        train_rows,
        val_rows,
        test_rows,
    )


# ============================================================
# PRINT SPLIT
# ============================================================

def print_split(
    train_ids,
    val_ids,
    test_ids,
    train_rows,
    val_rows,
    test_rows,
):

    print()
    print("=" * 60)
    print("IDENTITY-LEVEL DATASET SPLIT")
    print("=" * 60)

    print(
        f"Train identities : {len(train_ids)}"
    )

    print(
        f"Validation identities : {len(val_ids)}"
    )

    print(
        f"Test identities : {len(test_ids)}"
    )

    print()

    print(
        f"Train images : {len(train_rows)}"
    )

    print(
        f"Validation images : {len(val_rows)}"
    )

    print(
        f"Test images : {len(test_rows)}"
    )

    print()

    print(
        "IMPORTANT:"
    )

    print(
        "The same identity never appears "
        "in more than one split."
    )

    print("=" * 60)


# ============================================================
# SAVE SPLIT
# ============================================================

def save_split(
    train_ids,
    val_ids,
    test_ids,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = {

        "seed": SEED,

        "train_identities": train_ids,

        "validation_identities": val_ids,

        "test_identities": test_ids,

        "train_identity_count": len(
            train_ids
        ),

        "validation_identity_count": len(
            val_ids
        ),

        "test_identity_count": len(
            test_ids
        ),
    }

    with SPLIT_FILE.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
        )


# ============================================================
# MODEL
# ============================================================

def create_model():

    print()
    print(
        "Loading ResNet18 architecture..."
    )

    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    # Binary:
    # 0 = match
    # 1 = mismatch

    model.fc = nn.Linear(
        model.fc.in_features,
        2,
    )

    model.to(DEVICE)

    return model


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(rows):

    counts = {
        0: 0,
        1: 0,
    }

    for row in rows:

        label = (
            0
            if row["label"] == "match"
            else 1
        )

        counts[label] += 1

    total = (
        counts[0]
        + counts[1]
    )

    weights = []

    for class_id in [0, 1]:

        if counts[class_id] == 0:

            weights.append(1.0)

        else:

            weights.append(
                total
                / (
                    2
                    * counts[class_id]
                )
            )

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE,
    )


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
):

    model.train()

    running_loss = 0.0

    all_labels = []

    all_predictions = []

    for (
        images,
        labels,
        _,
        _,
        _,
    ) in loader:

        images = images.to(
            DEVICE
        )

        labels = labels.to(
            DEVICE
        )

        optimizer.zero_grad()

        logits = model(images)

        loss = criterion(
            logits,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item()
            * images.size(0)
        )

        predictions = torch.argmax(
            logits,
            dim=1
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

    loss = (
        running_loss
        / len(loader.dataset)
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    return loss, accuracy


# ============================================================
# VALIDATION
# ============================================================

def evaluate_model(
    model,
    loader,
    criterion,
):

    model.eval()

    running_loss = 0.0

    all_labels = []

    all_predictions = []

    all_probabilities = []

    with torch.no_grad():

        for (
            images,
            labels,
            _,
            _,
            _,
        ) in loader:

            images = images.to(
                DEVICE
            )

            labels = labels.to(
                DEVICE
            )

            logits = model(images)

            loss = criterion(
                logits,
                labels
            )

            running_loss += (
                loss.item()
                * images.size(0)
            )

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities[:, 1]
                .cpu()
                .numpy()
            )

    loss = (
        running_loss
        / len(loader.dataset)
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    return (
        loss,
        accuracy,
        all_labels,
        all_predictions,
        all_probabilities,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed()

    print("=" * 60)
    print("IDENTITY-IMPERSONATION MODEL TRAINING")
    print("=" * 60)

    print(
        f"Device: {DEVICE}"
    )

    print()

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    rows = load_metadata()

    print(
        f"Total metadata records : {len(rows)}"
    )

    validate_dataset(rows)

    # --------------------------------------------------------
    # Create identity-level split
    # --------------------------------------------------------

    (
        train_ids,
        val_ids,
        test_ids,
        train_rows,
        val_rows,
        test_rows,
    ) = create_identity_split(rows)

    print_split(
        train_ids,
        val_ids,
        test_ids,
        train_rows,
        val_rows,
        test_rows,
    )

    save_split(
        train_ids,
        val_ids,
        test_ids,
    )

    # --------------------------------------------------------
    # Remove reference images from classifier
    #
    # Reference images are used later as the identity
    # reference. The actual binary classifier learns:
    #
    # match    = same person
    # mismatch = different person
    # --------------------------------------------------------

    train_rows = [
        row
        for row in train_rows
        if row["label"] != "reference"
    ]

    val_rows = [
        row
        for row in val_rows
        if row["label"] != "reference"
    ]

    test_rows = [
        row
        for row in test_rows
        if row["label"] != "reference"
    ]

    print()
    print(
        "Classifier images after removing "
        "reference images:"
    )

    print(
        f"Train : {len(train_rows)}"
    )

    print(
        f"Validation : {len(val_rows)}"
    )

    print(
        f"Test : {len(test_rows)}"
    )

    # --------------------------------------------------------
    # Datasets
    # --------------------------------------------------------

    train_dataset = IdentityDataset(
        train_rows,
        TRAIN_TRANSFORM,
    )

    val_dataset = IdentityDataset(
        val_rows,
        EVAL_TRANSFORM,
    )

    test_dataset = IdentityDataset(
        test_rows,
        EVAL_TRANSFORM,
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

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = create_model()

    # --------------------------------------------------------
    # Class-weighted loss
    # --------------------------------------------------------

    class_weights = calculate_class_weights(
        train_rows
    )

    print()
    print(
        "Class weights:"
    )

    print(
        f"match    : {class_weights[0].item():.4f}"
    )

    print(
        f"mismatch : {class_weights[1].item():.4f}"
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    best_val_f1 = -1.0

    print()
    print("=" * 60)
    print("TRAINING")
    print("=" * 60)

    for epoch in range(
        1,
        EPOCHS + 1,
    ):

        train_loss, train_accuracy = (
            train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
            )
        )

        (
            val_loss,
            val_accuracy,
            val_labels,
            val_predictions,
            _,
        ) = evaluate_model(
            model,
            val_loader,
            criterion,
        )

        val_f1 = f1_score(
            val_labels,
            val_predictions,
            zero_division=0,
        )

        scheduler.step(
            val_f1
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f} | "
            f"Val F1: {val_f1:.4f}"
        )

        if val_f1 > best_val_f1:

            best_val_f1 = val_f1

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "architecture":
                        "resnet18",

                    "num_classes":
                        2,

                    "class_mapping":
                        {
                            "match": 0,
                            "mismatch": 1,
                        },

                    "seed":
                        SEED,

                    "best_val_f1":
                        best_val_f1,
                },
                CHECKPOINT_FILE,
            )

    # ========================================================
    # LOAD BEST MODEL
    # ========================================================

    print()
    print(
        "Loading best checkpoint..."
    )

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=DEVICE,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # ========================================================
    # FINAL TEST
    # ========================================================

    (
        test_loss,
        test_accuracy,
        test_labels,
        test_predictions,
        test_probabilities,
    ) = evaluate_model(
        model,
        test_loader,
        criterion,
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            test_labels,
            test_predictions,
        )
    )

    precision = precision_score(
        test_labels,
        test_predictions,
        zero_division=0,
    )

    recall = recall_score(
        test_labels,
        test_predictions,
        zero_division=0,
    )

    f1 = f1_score(
        test_labels,
        test_predictions,
        zero_division=0,
    )

    cm = confusion_matrix(
        test_labels,
        test_predictions,
    )

    # ========================================================
    # RESULTS
    # ========================================================

    print()
    print("=" * 60)
    print("IDENTITY MODEL TEST RESULTS")
    print("=" * 60)

    print(
        f"Accuracy          : {test_accuracy:.4f}"
    )

    print(
        f"Balanced Accuracy : {balanced_accuracy:.4f}"
    )

    print(
        f"Precision         : {precision:.4f}"
    )

    print(
        f"Recall            : {recall:.4f}"
    )

    print(
        f"F1                : {f1:.4f}"
    )

    print()
    print(
        "Confusion matrix:"
    )

    print(cm)

    print()

    print(
        classification_report(
            test_labels,
            test_predictions,
            target_names=[
                "match",
                "mismatch",
            ],
            zero_division=0,
        )
    )

    # ========================================================
    # SAVE METRICS
    # ========================================================

    metrics = {

        "accuracy": float(
            test_accuracy
        ),

        "balanced_accuracy": float(
            balanced_accuracy
        ),

        "precision": float(
            precision
        ),

        "recall": float(
            recall
        ),

        "f1": float(
            f1
        ),

        "confusion_matrix":
            cm.tolist(),

        "dataset":
            "synthetic",

        "total_identities":
            len(
                train_ids
            )
            + len(val_ids)
            + len(test_ids),

        "train_identities":
            len(train_ids),

        "validation_identities":
            len(val_ids),

        "test_identities":
            len(test_ids),

        "train_images":
            len(train_rows),

        "validation_images":
            len(val_rows),

        "test_images":
            len(test_rows),

        "class_mapping":
            {
                "match": 0,
                "mismatch": 1,
            },

        "checkpoint":
            str(CHECKPOINT_FILE),
    }

    with METRICS_FILE.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            metrics,
            f,
            indent=2,
        )

    # ========================================================
    # SAVE TEST PREDICTIONS
    # ========================================================

    with PREDICTIONS_FILE.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            [
                "identity_id",
                "image_path",
                "actual_label",
                "predicted_label",
                "mismatch_probability",
                "match_probability",
                "correct",
            ]
        )

        for index, row in enumerate(
            test_rows
        ):

            actual = row[
                "label"
            ]

            predicted = (
                "mismatch"
                if test_predictions[index] == 1
                else "match"
            )

            mismatch_probability = float(
                test_probabilities[index]
            )

            match_probability = (
                1.0
                - mismatch_probability
            )

            writer.writerow(
                [
                    row["identity_id"],
                    row["image_path"],
                    actual,
                    predicted,
                    mismatch_probability,
                    match_probability,
                    predicted == actual,
                ]
            )

    # ========================================================
    # COMPLETE
    # ========================================================

    print()
    print("=" * 60)
    print("IDENTITY MODEL TRAINING COMPLETE")
    print("=" * 60)

    print(
        f"Checkpoint:\n{CHECKPOINT_FILE}"
    )

    print(
        f"\nMetrics:\n{METRICS_FILE}"
    )

    print(
        f"\nDataset split:\n{SPLIT_FILE}"
    )

    print(
        f"\nTest predictions:\n{PREDICTIONS_FILE}"
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "This model was trained and evaluated "
        "on synthetic identity data."
    )

    print(
        "The test split is identity-level, "
        "so test identities were not used "
        "during training."
    )

    print(
        "Synthetic performance must NOT be "
        "presented as real-world biometric "
        "verification accuracy."
    )

    print("=" * 60)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()