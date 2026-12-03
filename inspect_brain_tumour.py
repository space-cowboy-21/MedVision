
from pathlib import Path
from PIL import Image
import hashlib

BASE_DIR = Path("data/raw/brain_tumour")
SPLITS = ["Training", "Testing"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}

seen = {}
corrupted = []
counts = {}

for split in SPLITS:
    for class_dir in sorted((BASE_DIR / split).iterdir()):
        if not class_dir.is_dir():
            continue

        valid_count = 0

        for image_path in class_dir.iterdir():
            if image_path.suffix.lower() not in EXTENSIONS:
                continue

            try:
                with Image.open(image_path) as image:
                    image.verify()

                file_hash = hashlib.sha256(
                    image_path.read_bytes()
                ).hexdigest()

                valid_count += 1

                if file_hash in seen:
                    print("DUPLICATE:")
                    print("  First:", seen[file_hash])
                    print("  Found:", image_path)
                else:
                    seen[file_hash] = image_path

            except Exception:
                corrupted.append(image_path)

        counts[f"{split}/{class_dir.name}"] = valid_count

print("\nIMAGE COUNTS")

for folder, count in counts.items():
    print(f"{folder}: {count}")

print("\nCORRUPTED IMAGES:", len(corrupted))

for path in corrupted:
    print(path)

print("\nUNIQUE IMAGE FILES:", len(seen))
