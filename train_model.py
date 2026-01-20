import pandas as pd
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf

df = pd.read_csv("phone_usage_data.csv")

encoder = LabelEncoder()
df["label"] = encoder.fit_transform(df["label"])

X = df[["screen_time", "unlocks", "night_usage"]]
y = df["label"]

model = tf.keras.Sequential([
    tf.keras.layers.Dense(8, activation="relu", input_shape=(3,)),
    tf.keras.layers.Dense(3, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(X, y, epochs=50)

model.save("phone_usage_model.keras")

print("Phone usage model trained")
