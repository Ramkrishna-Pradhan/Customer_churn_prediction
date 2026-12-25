
import tensorflow as tf

from tensorflow.keras.models import Sequential # type:ignore
from tensorflow.keras.layers import Dense,Dropout,Input # type:ignore


def build_model(input_dim):

    model = Sequential([

        Input(shape=(input_dim,)),

        Dense(64, activation="relu"),
        Dropout(0.3),

        Dense(32, activation="relu"),
        Dropout(0.2),

        Dense(1, activation="sigmoid")

    ])

    model.compile(

        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc")
        ]

    )

    return model
