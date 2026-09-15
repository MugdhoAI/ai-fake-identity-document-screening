from pathlib import Path
import csv
import hashlib
from collections import Counter, defaultdict

import cv2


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

EXPECTED_IDENTITIES = 100
EXPECTED_IMAGES_PER_IDENTITY = 3

EXPECTED_LABELS = {
    "reference",
    "match",
    "mismatch",
}


# ============================================================
# HELPERS
# ============================================================

def file_hash(path: Path) -> str:
    """Return MD5 hash of a file."""

    md5 = hashlib.md5()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            md5.update(chunk)

    return md5.hexdigest()


def image_info(path: Path):
    """Read image and return basic information."""

    image = cv2.imread(str(path))

    if image is None:
        return None

    height, width = image.shape[:2]
    channels = image.shape[2] if len(image.shape) == 3 else 1

    return {
        "width": width,
        "height": height,
        "channels": channels,
        "size": image.size,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("IDENTITY DATASET VERIFICATION")
    print("=" * 60)

    # --------------------------------------------------------
    # Check files/directories
    # --------------------------------------------------------

    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata file not found:\n{METADATA_FILE}"
        )

    if not IMAGES_DIR.exists():
        raise FileNotFoundError(
            f"Images directory not found:\n{IMAGES_DIR}"
        )

    # --------------------------------------------------------
    # Read metadata
    # --------------------------------------------------------

    with METADATA_FILE.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as f:

        rows = list(csv.DictReader(f))

    print()
    print(f"Metadata records : {len(rows)}")

    # --------------------------------------------------------
    # Basic counters
    # --------------------------------------------------------

    total = len(rows)

    readable = 0
    unreadable = 0
    missing = 0

    reference_count = 0
    match_count = 0
    mismatch_count = 0

    problems = []

    hashes = {}
    duplicate_files = []

    identity_records = defaultdict(list)

    # --------------------------------------------------------
    # Validate metadata records
    # --------------------------------------------------------

    required_columns = {
        "identity_id",
        "image_path",
        "image_type",
        "label",
        "pair_id",
    }

    actual_columns = set(rows[0].keys()) if rows else set()

    missing_columns = required_columns - actual_columns

    if missing_columns:

        problems.append(
            (
                "metadata.csv",
                f"MISSING COLUMNS: {sorted(missing_columns)}"
            )
        )

    # --------------------------------------------------------
    # Process every record
    # --------------------------------------------------------

    for row in rows:

        identity_id = row.get("identity_id", "").strip()
        image_path_value = row.get("image_path", "").strip()
        image_type = row.get("image_type", "").strip()
        label = row.get("label", "").strip()
        pair_id = row.get("pair_id", "").strip()

        # ----------------------------------------------------
        # Metadata validation
        # ----------------------------------------------------

        if not identity_id:
            problems.append(
                (
                    image_path_value,
                    "MISSING IDENTITY_ID"
                )
            )

        if not pair_id:
            problems.append(
                (
                    image_path_value,
                    "MISSING PAIR_ID"
                )
            )

        if identity_id != pair_id:
            problems.append(
                (
                    image_path_value,
                    "IDENTITY_ID / PAIR_ID MISMATCH"
                )
            )

        if label not in EXPECTED_LABELS:
            problems.append(
                (
                    image_path_value,
                    f"INVALID LABEL: {label}"
                )
            )

        # ----------------------------------------------------
        # Identity grouping
        # ----------------------------------------------------

        identity_records[identity_id].append(row)

        # ----------------------------------------------------
        # Label counters
        # ----------------------------------------------------

        if label == "reference":
            reference_count += 1

        elif label == "match":
            match_count += 1

        elif label == "mismatch":
            mismatch_count += 1

        # ----------------------------------------------------
        # Image path
        # ----------------------------------------------------

        if not image_path_value:

            unreadable += 1

            problems.append(
                (
                    identity_id,
                    "EMPTY IMAGE PATH"
                )
            )

            continue

        image_path = ROOT / Path(image_path_value)

        if not image_path.exists():

            missing += 1

            problems.append(
                (
                    image_path_value,
                    "FILE NOT FOUND"
                )
            )

            continue

        # ----------------------------------------------------
        # Read image
        # ----------------------------------------------------

        info = image_info(image_path)

        if info is None:

            unreadable += 1

            problems.append(
                (
                    image_path_value,
                    "IMAGE COULD NOT BE READ"
                )
            )

            continue

        readable += 1

        # ----------------------------------------------------
        # Basic image validation
        # ----------------------------------------------------

        if info["width"] < 100 or info["height"] < 100:

            problems.append(
                (
                    image_path_value,
                    "IMAGE TOO SMALL"
                )
            )

        # ----------------------------------------------------
        # File hash
        # ----------------------------------------------------

        try:

            digest = file_hash(image_path)

            if digest in hashes:

                previous = hashes[digest]

                duplicate_files.append(
                    (
                        previous,
                        image_path_value,
                    )
                )

            else:

                hashes[digest] = image_path_value

        except Exception:

            problems.append(
                (
                    image_path_value,
                    "HASH CALCULATION FAILED"
                )
            )

    # ========================================================
    # IDENTITY-LEVEL VALIDATION
    # ========================================================

    identity_ids = sorted(identity_records.keys())

    identity_count = len(identity_ids)

    for identity_id in identity_ids:

        records = identity_records[identity_id]

        if len(records) != EXPECTED_IMAGES_PER_IDENTITY:

            problems.append(
                (
                    identity_id,
                    f"EXPECTED {EXPECTED_IMAGES_PER_IDENTITY} RECORDS, "
                    f"FOUND {len(records)}"
                )
            )

        labels = [r.get("label", "") for r in records]

        label_counter = Counter(labels)

        if label_counter["reference"] != 1:

            problems.append(
                (
                    identity_id,
                    "EXPECTED EXACTLY 1 REFERENCE"
                )
            )

        if label_counter["match"] != 1:

            problems.append(
                (
                    identity_id,
                    "EXPECTED EXACTLY 1 MATCH"
                )
            )

        if label_counter["mismatch"] != 1:

            problems.append(
                (
                    identity_id,
                    "EXPECTED EXACTLY 1 MISMATCH"
                )
            )

    # ========================================================
    # CHECK EXPECTED DATASET SIZE
    # ========================================================

    if identity_count != EXPECTED_IDENTITIES:

        problems.append(
            (
                "DATASET",
                f"EXPECTED {EXPECTED_IDENTITIES} IDENTITIES, "
                f"FOUND {identity_count}"
            )
        )

    expected_total = (
        EXPECTED_IDENTITIES
        * EXPECTED_IMAGES_PER_IDENTITY
    )

    if total != expected_total:

        problems.append(
            (
                "DATASET",
                f"EXPECTED {expected_total} RECORDS, "
                f"FOUND {total}"
            )
        )

    # ========================================================
    # CHECK IMAGE DIRECTORY
    # ========================================================

    actual_image_files = sorted(
        IMAGES_DIR.glob("*.png")
    )

    metadata_paths = set()

    for row in rows:

        value = row.get("image_path", "").strip()

        if value:
            metadata_paths.add(
                Path(value).name
            )

    actual_names = {
        path.name
        for path in actual_image_files
    }

    missing_from_metadata = actual_names - metadata_paths
    missing_from_directory = metadata_paths - actual_names

    for name in sorted(missing_from_metadata):

        problems.append(
            (
                name,
                "IMAGE EXISTS BUT NOT IN METADATA"
            )
        )

    for name in sorted(missing_from_directory):

        problems.append(
            (
                name,
                "METADATA IMAGE DOES NOT EXIST"
            )
        )

    # ========================================================
    # RESULTS
    # ========================================================

    print()
    print("=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    print(
        f"Identity count       : {identity_count}"
    )

    print(
        f"Expected identities  : {EXPECTED_IDENTITIES}"
    )

    print(
        f"Metadata records     : {total}"
    )

    print(
        f"Expected records     : {expected_total}"
    )

    print(
        f"Image files          : {len(actual_image_files)}"
    )

    print(
        f"Readable images      : {readable}"
    )

    print(
        f"Unreadable images    : {unreadable}"
    )

    print(
        f"Missing files        : {missing}"
    )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    print()
    print("LABEL DISTRIBUTION")
    print("-" * 40)

    print(
        f"Reference images    : {reference_count}"
    )

    print(
        f"Match documents     : {match_count}"
    )

    print(
        f"Mismatch documents  : {mismatch_count}"
    )

    # --------------------------------------------------------
    # Identity structure
    # --------------------------------------------------------

    print()
    print("IDENTITY STRUCTURE")
    print("-" * 40)

    valid_identity_count = 0

    for identity_id in identity_ids:

        records = identity_records[identity_id]

        labels = {
            r.get("label", "")
            for r in records
        }

        if (
            len(records) == 3
            and labels == {
                "reference",
                "match",
                "mismatch",
            }
        ):

            valid_identity_count += 1

    print(
        f"Valid identity pairs : "
        f"{valid_identity_count}/{identity_count}"
    )

    # --------------------------------------------------------
    # Duplicate hashes
    # --------------------------------------------------------

    print()
    print("FILE UNIQUENESS")
    print("-" * 40)

    print(
        f"Unique file hashes   : {len(hashes)}"
    )

    print(
        f"Duplicate files      : {len(duplicate_files)}"
    )

    # ========================================================
    # IMPORTANT NOTE ABOUT FACE DETECTION
    # ========================================================

    print()
    print("=" * 60)
    print("FACE DETECTION")
    print("=" * 60)

    print(
        "Face detection is intentionally NOT used as a dataset "
        "validity requirement."
    )

    print()
    print(
        "Reason:"
    )

    print(
        "The current synthetic specimens may contain generated/"
        "stylized faces that OpenCV Haar Cascade cannot reliably "
        "detect."
    )

    print()
    print(
        "Identity verification should be performed by the actual "
        "face-embedding/identity model, not by Haar detection."
    )

    # ========================================================
    # STATUS
    # ========================================================

    print()
    print("=" * 60)
    print("VERIFICATION STATUS")
    print("=" * 60)

    if not problems:

        print("STATUS: PASS")

        print()
        print(
            "The synthetic identity dataset is structurally valid."
        )

        print(
            "All metadata records have corresponding readable images."
        )

        print(
            "Each identity contains exactly:"
        )

        print(
            "  - 1 reference image"
        )

        print(
            "  - 1 genuine/match document"
        )

        print(
            "  - 1 impersonated/mismatch document"
        )

    else:

        print("STATUS: WARNINGS FOUND")

        print()
        print(
            f"Problems detected : {len(problems)}"
        )

        print()
        print("First 20 problems:")
        print("-" * 60)

        for path, reason in problems[:20]:

            print(
                f"{reason:40} {path}"
            )

    # ========================================================
    # FINAL INFORMATION
    # ========================================================

    print()
    print("=" * 60)
    print("IDENTITY DATASET VERIFICATION COMPLETE")
    print("=" * 60)

    print()
    print("Next step:")
    print(
        "Train the identity-impersonation model using identity-level "
        "train/validation/test splitting."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()