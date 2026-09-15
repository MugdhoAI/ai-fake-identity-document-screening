from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import random

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "datasets" / "demo"
OUT.mkdir(parents=True, exist_ok=True)


def get_font(size):
    font_path = Path("C:/Windows/Fonts/arial.ttf")

    if font_path.exists():
        return ImageFont.truetype(str(font_path), size)

    return ImageFont.load_default()


def create_base_document(name, number, variant=0):
    """
    Create a fictional identity specimen.
    This is NOT a real government document.
    """

    image = Image.new(
        "RGB",
        (1100, 690),
        "#e9f1ed"
    )

    draw = ImageDraw.Draw(image)

    # Border
    draw.rectangle(
        (22, 22, 1078, 668),
        outline="#1a5660",
        width=6
    )

    # Header
    draw.text(
        (65, 55),
        "REPUBLIC OF DEMO LAND",
        font=get_font(34),
        fill="#164c59"
    )

    draw.text(
        (65, 105),
        "IDENTITY SPECIMEN / NOT VALID",
        font=get_font(20),
        fill="#b23345"
    )

    # Different fictional portrait for each genuine specimen
    if variant == 0:
        skin = "#e0b18d"
        shirt = "#405c78"
        hair = "#3b2b25"
    else:
        skin = "#c98f6f"
        shirt = "#596f45"
        hair = "#252525"

    # Photo background
    draw.rectangle(
        (70, 180, 330, 510),
        fill="#9bb8c1" if variant == 0 else "#b4c3a8"
    )

    # Hair
    draw.ellipse(
        (125, 215, 270, 350),
        fill=hair
    )

    # Face
    draw.ellipse(
        (135, 230, 265, 365),
        fill=skin
    )

    # Body
    draw.polygon(
        [(90, 490), (300, 490), (260, 365), (135, 365)],
        fill=shirt
    )

    # Variant-specific small detail
    if variant == 1:
        draw.rectangle(
            (190, 285, 210, 292),
            fill="#202020"
        )

    # Fields
    fields = [
        ("Name", name),
        ("DOB", "12/05/2002"),
        ("Gender", "Male"),
        ("ID Number", number),
        ("Nationality", "Demo Land"),
    ]

    for i, (key, value) in enumerate(fields):

        y = 190 + i * 70

        draw.text(
            (395, y),
            f"{key}:",
            font=get_font(22),
            fill="#42545a"
        )

        draw.text(
            (575, y),
            value,
            font=get_font(24),
            fill="#101c22"
        )

    draw.text(
        (790, 610),
        "SPECIMEN / DEMO",
        font=get_font(18),
        fill="#b23345"
    )

    return image


def create_text_tampered():
    image = create_base_document(
        "Rahul Kumar",
        "XXXX-1234",
        variant=0
    )

    draw = ImageDraw.Draw(image)

    # Cover original ID number
    draw.rectangle(
        (565, 400, 910, 445),
        fill="#f7f7e8"
    )

    # Insert altered number
    draw.text(
        (575, 400),
        "XXXX-9999",
        font=get_font(24),
        fill="#101c22"
    )

    return image


def create_photo_tampered():
    image = create_base_document(
        "Rahul Kumar",
        "XXXX-1234",
        variant=0
    )

    draw = ImageDraw.Draw(image)

    # Replace portrait with an obviously altered synthetic portrait
    draw.rectangle(
        (70, 180, 330, 510),
        fill="#c7b0ce"
    )

    draw.ellipse(
        (125, 230, 275, 380),
        fill="#d9a27f"
    )

    draw.rectangle(
        (105, 390, 295, 510),
        fill="#654b7c"
    )

    draw.text(
        (115, 330),
        "ALTERED",
        font=get_font(22),
        fill="#60254d"
    )

    return image


def create_deepfake_specimen():
    image = create_base_document(
        "Rahul Kumar",
        "XXXX-1234",
        variant=1
    )

    draw = ImageDraw.Draw(image)

    # Synthetic-looking facial modifications
    draw.ellipse(
        (135, 230, 265, 365),
        fill="#d6a07e"
    )

    # Artificial facial landmarks
    draw.ellipse(
        (165, 285, 180, 300),
        fill="#111111"
    )

    draw.ellipse(
        (220, 285, 235, 300),
        fill="#111111"
    )

    draw.arc(
        (175, 310, 225, 345),
        start=10,
        end=170,
        fill="#6b3030",
        width=4
    )

    draw.text(
        (105, 465),
        "SYNTHETIC FACE",
        font=get_font(18),
        fill="#60254d"
    )

    return image


def main():

    # --------------------------------------------------------
    # Genuine specimen 1
    # --------------------------------------------------------

    create_base_document(
        "Rahul Kumar",
        "XXXX-1234",
        variant=0
    ).save(OUT / "demo_real_01.png")

    # --------------------------------------------------------
    # Genuine specimen 2
    # --------------------------------------------------------

    create_base_document(
        "Aman Verma",
        "XXXX-5678",
        variant=1
    ).save(OUT / "demo_real_02.png")

    # --------------------------------------------------------
    # Text tampering
    # --------------------------------------------------------

    create_text_tampered().save(
        OUT / "demo_text_tampered_01.png"
    )

    # --------------------------------------------------------
    # Photo tampering
    # --------------------------------------------------------

    create_photo_tampered().save(
        OUT / "demo_photo_tampered_01.png"
    )

    # --------------------------------------------------------
    # Deepfake-style synthetic face
    # --------------------------------------------------------

    create_deepfake_specimen().save(
        OUT / "demo_deepfake_01.png"
    )

    print()
    print("=" * 60)
    print("DEMO DATASET CREATED")
    print("=" * 60)
    print()
    print(f"Output directory: {OUT}")
    print()
    print("Created:")
    print("  - demo_real_01.png")
    print("  - demo_real_02.png")
    print("  - demo_text_tampered_01.png")
    print("  - demo_photo_tampered_01.png")
    print("  - demo_deepfake_01.png")
    print()
    print("All documents are fictional specimens.")
    print("=" * 60)


if __name__ == "__main__":
    main()