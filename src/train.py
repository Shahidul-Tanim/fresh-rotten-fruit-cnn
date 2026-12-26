"""Build and train the CNN. Usage: python src/train.py"""
import json
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from config import *
from data import load

def build_model():
    m = models.Sequential([
        layers.Input((IMG_SIZE, IMG_SIZE, 3)),
        # augmentation: active only during fit(), never on val/test
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.15),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomContrast(0.1),
        layers.Rescaling(1 / 255),                     # normalisation
    ])
    for filters in (32, 64, 128, 128):                 # feature extraction
        m.add(layers.Conv2D(filters, 3, padding="same", activation="relu"))
        m.add(layers.MaxPooling2D())
    m.add(layers.GlobalAveragePooling2D())
    m.add(layers.Dropout(0.3))
    m.add(layers.Dense(64, activation="relu"))
    m.add(layers.Dense(1, activation="sigmoid"))       # P(rotten)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy", metrics=["accuracy"])
    return m

if __name__ == "__main__":
    tf.keras.utils.set_random_seed(SEED)
    x_train, y_train, _ = load("train")
    x_val, y_val, _ = load("val")
    model = build_model()
    model.summary()
    MODEL_PATH.parent.mkdir(exist_ok=True)
    history = model.fit(x_train, y_train, validation_data=(x_val, y_val),
        epochs=60, batch_size=32, callbacks=[
            callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4),
            callbacks.ModelCheckpoint(str(MODEL_PATH), monitor="val_loss", save_best_only=True)])
    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    (RESULTS / "history.json").write_text(json.dumps(hist))
