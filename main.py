"""
FINAL WORKING VERSION
Image Quality Classification Project
------------------------------------

This file performs:

1) Blur detection (Variance of Laplacian)
2) CNN classification (Functional API)
3) Feature extraction from CNN
4) K-Means clustering on features
5) Combined pipeline for a sample image

Fully stable version.
"""

import os
import cv2
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import tensorflow as tf  # type: ignore
from tensorflow import keras  # type: ignore
from tensorflow.keras import layers, models  # type: ignore

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

# CHANGE THIS PATH TO YOUR OWN DATASET LOCATION!
DATA_DIR = r"C:\Users\mohit\Desktop\Imgrec\kanMain\data\caltech-101"

# Folder to save model + arrays
MODELS_DIR = "../models"
os.makedirs(MODELS_DIR, exist_ok=True)

# Image size for CNN input
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15  # use can increase to 25 or more for better accuracy
NUM_CLUSTERS = 10

# Blur threshold
BLUR_THRESHOLD = 100.0


# ---------------------------------------------------------
# BLUR DETECTION
# ---------------------------------------------------------

def compute_blur_score(image_path):
    """Return variance of Laplacian (higher = clearer image)."""

    if not os.path.exists(image_path):
        print(f"[Warning] Image not found: {image_path}")
        return 0.0

    img = cv2.imread(image_path)
    if img is None:
        print(f"[Warning] Could not read image: {image_path}")
        return 0.0

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return lap.var()


def label_blur(variance, threshold=BLUR_THRESHOLD):
    """Return CLEAR or BLURRY based on threshold."""
    return "BLURRY" if variance < threshold else "CLEAR"


def demo_blur_detection(sample_image_path):
    score = compute_blur_score(sample_image_path)
    quality = label_blur(score)
    print(f"[Blur Module] Variance: {score:.2f} | Quality: {quality}")


# ---------------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------------
def create_datasets(data_dir, img_size=IMG_SIZE, batch_size=BATCH_SIZE):

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=img_size,
        batch_size=batch_size
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=img_size,
        batch_size=batch_size
    )

    class_names = train_ds.class_names
    print(f"[Data] Classes ({len(class_names)}): {class_names[:10]}...")

    # Prefetch + cache + shuffle
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.shuffle(1000).cache().prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)

    return train_ds, val_ds, class_names

# ---------------------------------------------------------
# BUILD CNN MODEL (Functional API)
# ---------------------------------------------------------

def build_cnn_model(input_shape, num_classes):

    # Use EfficientNetV2B0 (compatible with TF 2.16)
    base_model = tf.keras.applications.EfficientNetV2B0(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
        pooling=None
    )

    # Allow fine tuning (optional)
    base_model.trainable = True

    # Freeze some early layers (recommended)
    for layer in base_model.layers[:100]:
        layer.trainable = False

    # Input layer
    inputs = keras.Input(shape=input_shape)

    # Preprocessing for EfficientNetV2
    x = tf.keras.applications.efficientnet_v2.preprocess_input(inputs)

    # Extract features
    x = base_model(x, training=True)

    # Global pooling
    x = layers.GlobalAveragePooling2D(name="feature_layer")(x)

    # Add dropout
    x = layers.Dropout(0.3)(x)

    # Final classifier
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()
    return model



# ---------------------------------------------------------
# TRAIN CNN
# ---------------------------------------------------------

def train_cnn_model(train_ds, val_ds, class_names):

    input_shape = IMG_SIZE + (3,)
    num_classes = len(class_names)

    model = build_cnn_model(input_shape, num_classes)

    # callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-6
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    # Save model in Keras format
    model_path = os.path.join(MODELS_DIR, "cnn_caltech101.keras")
    model.save(model_path)
    print(f"[Model] Saved to: {model_path}")

    return model, history


# -------------------------------------------------------------
# FEATURE EXTRACTION
# -------------------------------------------------------------

def build_feature_extractor(trained_model):
    """
    Build a model that outputs the vector from the 'feature_layer'
    (GlobalAveragePooling2D) of the trained EfficientNet model.
    """
    # Get the GAP feature layer
    feature_layer = trained_model.get_layer("feature_layer")

    # Build a new model that outputs ONLY the feature vector
    feature_model = keras.Model(
        inputs=trained_model.input,
        outputs=feature_layer.output
    )

    return feature_model



def extract_features(feature_model, dataset):
    """
    Loop over dataset and extract deep feature vectors.
    These features will be used for K-Means clustering.
    """
    all_features = []
    all_labels = []

    print("[Features] Extracting deep features...")

    # Loop through batches
    for batch_images, batch_labels in tqdm(dataset):
        # Predict feature vectors (no classifier)
        feats = feature_model.predict(batch_images, verbose=0)

        # Collect results
        all_features.append(feats)
        all_labels.append(batch_labels.numpy())

    # Combine batches into final matrices
    features = np.concatenate(all_features, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    print(f"[Features] Feature matrix: {features.shape}")
    return features.astype(np.float64), labels


# -------------------------------------------------------------
# K-MEANS CLUSTERING
# -------------------------------------------------------------

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib

def run_kmeans(features, num_clusters=NUM_CLUSTERS):

    # Scale features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    # Run K-Means
    kmeans = KMeans(
        n_clusters=num_clusters,
        random_state=42,
        n_init="auto"      # IMPORTANT FIX
    )

    cluster_ids = kmeans.fit_predict(features_scaled)

    print("[KMeans] Done.")
    print("[KMeans] Cluster counts:", np.bincount(cluster_ids))
    print("[KMeans] Cluster centers shape:", kmeans.cluster_centers_.shape)

    # Save results
    np.save(os.path.join(MODELS_DIR, "features_scaled.npy"), features_scaled)
    np.save(os.path.join(MODELS_DIR, "cluster_ids.npy"), cluster_ids)

    # Save scaler for later use
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    return cluster_ids, kmeans, scaler


#---------------------------------------------------------
# ---------------------------------------------------------
# PIPELINE FOR SINGLE IMAGE
# ---------------------------------------------------------
#---------------------------------------------------------

def predict_single_image(model, class_names, image_path, feature_model=None, kmeans=None, scaler=None):
    print(f"\n[Pipeline] Running on image: {image_path}")

    # --------------------------
    # 1. Blur Detection
    # --------------------------
    blur_score = compute_blur_score(image_path)
    blur_label = label_blur(blur_score)
    print(f" Blur score: {blur_score:.2f} ({blur_label})")

    # --------------------------
    # 2. Load + Preprocess Image for CNN
    # --------------------------
    img = tf.keras.utils.load_img(image_path, target_size=IMG_SIZE)
    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    # EfficientNet preprocessing
    img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)

    # --------------------------
    # 3. CNN Classification
    # --------------------------
    probs = model.predict(img_array)[0]
    pred_idx = np.argmax(probs)
    pred_class = class_names[pred_idx]

    print(f" Predicted class: {pred_class} ({probs[pred_idx]:.3f})")

    # --------------------------
    # 4. K-Means Cluster Assignment (if provided)
    # --------------------------
    if feature_model is not None and kmeans is not None and scaler is not None:
        # Extract deep features
        feature_vector = feature_model.predict(img_array)[0]

        # Scale features
        feature_vector_scaled = scaler.transform([feature_vector]).astype(np.float64)

        # Predict cluster ID
        cluster_id = kmeans.predict(feature_vector_scaled)[0]

        print(f" Cluster ID: {cluster_id}")

        return pred_class, blur_label, cluster_id

    # --------------------------
    # If clustering not provided
    # --------------------------
    return pred_class, blur_label


#---------------------------------------------------------
# ---------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------
#---------------------------------------------------------
def main():

    tf.keras.backend.clear_session()

    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError("Dataset path incorrect. Fix DATA_DIR.")

    # --------------------------------------------
    # Load Dataset
    # --------------------------------------------
    train_ds, val_ds, class_names = create_datasets(DATA_DIR)

    # --------------------------------------------
    # Blur detection demo on a sample image
    # --------------------------------------------
    sample_class = class_names[0]
    sample_path = os.path.join(DATA_DIR, sample_class, os.listdir(os.path.join(DATA_DIR, sample_class))[0])

    print("\n=== DEMO: Blur detection ===")
    demo_blur_detection(sample_path)

    # --------------------------------------------
    # Train CNN
    # --------------------------------------------
    # --------------------------------------------
    # Train CNN (or Load Existing)
    # --------------------------------------------
    print("\n=== Checking for existing model ===")
    model_path = os.path.join(MODELS_DIR, "cnn_caltech101.keras")

    if os.path.exists(model_path):
        print(f"[Info] Found saved model at: {model_path}")
        print("[Info] Loading model... (Skipping training)")
        model = tf.keras.models.load_model(model_path)
    else:
        print("[Info] No saved model found. Starting training...")
        model, history = train_cnn_model(train_ds, val_ds, class_names)

    # --------------------------------------------
    # Feature Extraction
    # --------------------------------------------
    print("\n=== Extracting features ===")
    feature_model = build_feature_extractor(model)
    features, labels = extract_features(feature_model, train_ds)

    # --------------------------------------------
    # K-Means Clustering
    # --------------------------------------------
    print("\n=== Running K-Means clustering ===")
    cluster_ids, kmeans, scaler = run_kmeans(features)

    # --------------------------------------------
    # Single Image Test
    # --------------------------------------------
    print("\n=== Running final pipeline ===")
    predict_single_image(
        model,
        class_names,
        sample_path,
        feature_model=feature_model,
        kmeans=kmeans,
        scaler=scaler
    )

    # --------------------------------------------
    # Multiple Image Tests
    # --------------------------------------------
    print("\n=== Running visual tests on input images ===")
    test_images_folder(
        model,
        class_names,
        feature_model,
        kmeans,
        scaler
    )

    print("\nAll steps completed successfully!")


# ---------------------------------------------------------
# TEST MULTIPLE IMAGES + VISUAL OUTPUT
# ---------------------------------------------------------

def test_images_folder(model, class_names, feature_model, kmeans, scaler):
    """
    Run the full pipeline (blur + CNN classification + clustering)
    on all images in ./inputs/test_images and save visual results.
    """

    test_dir = "./inputs/test_images"
    os.makedirs(test_dir, exist_ok=True)  # Create if missing to avoid crash
    out_dir = "./outputs"
    os.makedirs(out_dir, exist_ok=True)

    print("\n=== Running tests on input images ===")

    for file in os.listdir(test_dir):
        if not file.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        image_path = os.path.join(test_dir, file)

        # -----------------------------------------------
        # (1) Blur Detection
        # -----------------------------------------------
        blur_score = compute_blur_score(image_path)
        blur_label = label_blur(blur_score)

        # -----------------------------------------------
        # (2) CNN Prediction
        # -----------------------------------------------
        img = tf.keras.utils.load_img(image_path, target_size=IMG_SIZE)
        img_arr = tf.keras.utils.img_to_array(img)
        img_arr = np.expand_dims(img_arr, axis=0)
        img_arr = tf.keras.applications.efficientnet.preprocess_input(img_arr)


        probs = model.predict(img_arr)[0]
        pred_idx = np.argmax(probs)
        pred_class = class_names[pred_idx]
        confidence = probs[pred_idx]

        # -----------------------------------------------
        # (3) KMeans Cluster Prediction
        # -----------------------------------------------
        feature_vec = feature_model.predict(img_arr)
        feature_vec_scaled = scaler.transform(feature_vec).astype(np.float64)
        cluster_id = kmeans.predict(feature_vec_scaled)[0]

        # -----------------------------------------------
        # (4) Visual Output
        # -----------------------------------------------
        img_disp = cv2.imread(image_path)
        img_disp = cv2.cvtColor(img_disp, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(5, 5))
        plt.imshow(img_disp)
        plt.axis("off")

        plt.title(
            f"Class: {pred_class} ({confidence:.2f})\n"
            f"Blur: {blur_label} ({blur_score:.1f})\n"
            f"Cluster: {cluster_id}",
            fontsize=10
        )

        save_path = os.path.join(out_dir, f"result_{file}.png")
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()

        print(f"[Saved] {save_path}")

    print("\n=== Testing complete! Check outputs/ folder ===")

# ------------------------
# END OF FILE
# ------------------------
if __name__ == "__main__":
    main()


