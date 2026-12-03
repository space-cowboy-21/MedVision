import csv
from pathlib import Path
from collections import Counter
from sklearn.model_selection import train_test_split

DATASET_PATH = Path("data/raw/pneumonia/train")
OUTPUT_PATH = Path("data/processed")
CLASSES = ["NORMAL", "PNEUMONIA"]
IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png"}

image_paths = []
labels = []

for class_name in CLASSES:

    class_path = DATASET_PATH / class_name

    if not class_path.exists():
        raise FileNotFoundError(f"Missing File : {class_path}")

    images = sorted(
        path for path in class_path.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    for image_path in images:
        image_paths.append(image_path.as_posix())
        labels.append(class_name)

#splits into ttraining and validation
train_paths, val_paths, train_labels, val_labels = train_test_split(
    image_paths, labels, 
    test_size=0.2,
    random_state=42,
    stratify = labels
)

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

def save(filenme, paths, labels):
    output_file = OUTPUT_PATH/filenme

    with open(output_file, "w", newline = "", encoding = "utf-8") as file:
         writer = csv.writer(file)
         writer.writerow(["image_path", "label"])
         writer.writerows(zip(paths, labels))

    print(f"File saved : {output_file}")

save("pneumonia_train.csv", train_paths, train_labels)
save("pneumonia_val.csv", val_paths, val_labels)
    
print("\nTraining Distribution : ")
print(Counter(train_labels))
print("\nValidation Distribution : ")
print(Counter(val_labels))

print(f"\nTotal images ",len(image_paths))
print(f"Training images ",len(train_paths))
print(f"validation images", len(val_paths))