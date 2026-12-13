
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "truthlens_cnn.onnx"

# Load the ONNX model
session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

def detect_ai_image(image_path):
    # Open and resize image
    image = Image.open(image_path).convert("RGB")
    image = image.resize((32, 32))

    # Convert image into NumPy array
    image_array = np.asarray(image, dtype=np.float32) / 255.0

    # Normalize image
    image_array = (image_array - 0.5) / 0.5

    # Change format from HWC to CHW
    image_array = np.transpose(image_array, (2, 0, 1))

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Run AI prediction
    outputs = session.run(
        None,
        {input_name: image_array}
    )

    logits = outputs[0][0]

    # Convert logits into probabilities
    exp_values = np.exp(logits - np.max(logits))
    probabilities = exp_values / np.sum(exp_values)

    fake_probability = float(probabilities[0])
    real_probability = float(probabilities[1])

    prediction = (
        "FAKE" if fake_probability > real_probability else "REAL"
    )

    confidence = max(fake_probability, real_probability) * 100

    return {
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "fake_probability": round(fake_probability * 100, 2),
        "real_probability": round(real_probability * 100, 2)
    }
