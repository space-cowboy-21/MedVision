from pathlib import Path
import tensorflow as tf
import pandas as pd

CSV_PATH = Path("data/processed/pneumonia_train.csv")

def load_and_preprocess_image(image_path):
    image_data = tf.io.read_file(image_path)
    image = tf.image.decode_image(
        image_data,
        channels = 3,
        expand_animations = False
    )

    image.set_shape([None, None, 3])
    resized_image = tf.image.resize(
        image,
        size = (224,224)
    )
    return resized_image


df = pd.read_csv(CSV_PATH)

LABEL_MAP = {
    "NORMAL": 0,
    "PNEUMONIA":1
}



image_paths = df["image_path"].values
encoded_label = df["label"].map(LABEL_MAP).values


VAL_CSV_PATH = Path("data/processed/pneumonia_val.csv")
val_df = pd.read_csv(VAL_CSV_PATH)
val_image_paths = val_df["image_path"].values
val_encoded_labels = val_df["label"].map(LABEL_MAP).values

dataset = tf.data.Dataset.from_tensor_slices(
    (image_paths, encoded_label)
)

print("\nDataset: ", dataset)

for image_path,label in dataset.take(3):
    print("Path: ", image_path.numpy().decode())
    print("Labels: ", label.numpy())

processed_image_data = dataset.map(
    lambda image_path, label: (
        load_and_preprocess_image(image_path), label
    )
)
for image, label in processed_image_data.take(1):
    print("Image shape:", image.shape)
    print("Image dtype:", image.dtype)
    print("Label:", label.numpy())


image_path = df.iloc[0]["image_path"]
label = df.iloc[0]["label"]
print("Image path:", image_path)
print("Image label:", label)


processed_image = load_and_preprocess_image(image_path)
print("\n Processed image shape: ", processed_image.shape)
print("Processed image data type: ", processed_image.dtype)


min_px = tf.reduce_min(processed_image)
max_px = tf.reduce_max(processed_image)

print("\nMinimum pixel value: ", min_px.numpy())
print("Maximum pixel value:", max_px.numpy())

BATCH_SIZE = 32
SHUFFLE_BUFFER = 1000

batched_dataset =(
    processed_image_data
    .shuffle(SHUFFLE_BUFFER)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

for images, labels in batched_dataset.take(1):
    print("\nBatch image shape:", images.shape)
    print("Batch labels shape:", labels.shape)



val_dataset = tf.data.Dataset.from_tensor_slices(
    (val_image_paths, val_encoded_labels)
)

val_dataset = val_dataset.map(
    lambda image_path, label: (
        load_and_preprocess_image(image_path),
        label
    )
)

val_dataset = (
    val_dataset
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)
for images, labels in val_dataset.take(1):
    print("\nValidation image shape:", images.shape)
    print("Validation labels shape:", labels.shape)