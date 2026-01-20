import tensorflow as tf
import numpy as np

interpreter = tf.lite.Interpreter(model_path="phone_usage_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Example phone usage data
input_data = np.array([[6, 70, 2]], dtype=np.float32)

interpreter.set_tensor(input_details[0]['index'], input_data)
interpreter.invoke()

output = interpreter.get_tensor(output_details[0]['index'])
prediction = np.argmax(output)

labels = ["Healthy", "Moderate", "Addicted"]
print("Phone Usage Health:", labels[prediction])

risk_scores = {
    "Healthy": 20,
    "Moderate": 55,
    "Addicted": 85
}

recommendations = {
    "Healthy": "Maintain current usage habits",
    "Moderate": "Reduce night usage and screen time",
    "Addicted": "Take digital detox and limit screen time"
}

state = labels[prediction]
print("Risk Score:", risk_scores[state], "/100")
print("Recommendation:", recommendations[state])
