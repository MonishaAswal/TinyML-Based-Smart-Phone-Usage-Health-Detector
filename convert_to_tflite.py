import tensorflow as tf

model = tf.keras.models.load_model("phone_usage_model.keras")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open("phone_usage_model.tflite", "wb") as f:
    f.write(tflite_model)

print("TinyML phone usage model created")
