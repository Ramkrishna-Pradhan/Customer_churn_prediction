
import numpy as np

from pathlib import Path

from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping,ReduceLROnPlateau #type:ignore

from src.model import build_model


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "saved_models"


def train_model():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load processed data
    data = np.load(MODEL_DIR / "processed_data.npz")

    X_train = data["X_train"]
    X_val = data["X_val"]

    y_train = data["y_train"]
    y_val = data["y_val"]

    # Calculate class weights
    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train.astype(int)
    )

    class_weights = {
        int(cls): float(weight)
        for cls, weight in zip(classes, weights)
    }

    print("Class weights:", class_weights)

    # Build ANN
    model = build_model(input_dim=X_train.shape[1])
    model.summary()

    # Callbacks
    callbacks = [

        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=0.00001
        )

    ]

    # Train model
    history = model.fit( X_train,y_train,validation_data=(X_val, y_val),epochs=100,batch_size=32,
                        class_weight=class_weights,callbacks=callbacks,verbose=1)

    # Save final model
    model.save(MODEL_DIR / "churn_model.keras")
    print("Model training completed!")

    return history


if __name__ == "__main__":
    train_model()
