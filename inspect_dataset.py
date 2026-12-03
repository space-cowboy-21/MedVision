from pathlib import Path
from collections import Counter
from PIL import Image


DATASET_PATH = Path("data/raw/pneumonia")
SPLITS = ["train", "test", "val"]
CLASSES = ["NORMAL", "PNEUMONIA"]
IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png"}


def inspect_image(image_path):
    try:
        with Image.open(image_path) as img:
            img.verify()       #structure validation

        with Image.open(image_path) as img:
            return True, img.size      #returns (wid, hgt)
        
    except Exception:
        return False, None



for split in SPLITS:
    print(f"\n{'=' * 45}")
    print(f"DATASET SPLIT: {split.upper()}")
    print(f"{'=' * 45}")

    total_images = 0
    valid_images = 0
    corrupt_images = 0

    class_count = Counter()
    dimensions_count = Counter()

    for class_name in CLASSES:

        class_path = DATASET_PATH / split / class_name

        if not class_path.exists():
            print(f"Missing Folder: {class_path}")
            continue

        images = [
            path for path in class_path.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ]

        class_count[class_name] = len(images)
        total_images += len(images)

        for image_path in images:

            is_valid, dimensions = inspect_image(image_path)

            if is_valid:
                valid_images += 1
                dimensions_count[dimensions] += 1
            else:
                corrupt_images += 1

        print(f"{class_name}: {len(images)} images")

    print(f"\nTotal Images: {total_images}")
    print(f"Valid Images: {valid_images}")
    print(f"Corrupted Images: {corrupt_images}")

    print("\nImage Dimensions:")
    for dimensions, count in dimensions_count.most_common(10):
        print(f"{dimensions}: {count} images")

    print("\nClass Distribution:")
    for class_name, count in class_count.items():
        percentage = (count / total_images * 100) if total_images else 0
        print(f"{class_name}: {percentage:.2f}%")
