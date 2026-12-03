
import numpy as np
from PIL import Image


def preprocess_image(image):

    if image is None:
        return None

    # Handle Gradio Sketchpad dictionary output
    if isinstance(image, dict):
        image = image.get("composite")

    if image is None:
        return None

    # Convert to grayscale
    image = Image.fromarray(image).convert("L")

    # Resize to 28x28
    image = image.resize((28, 28))

    # Convert to NumPy
    image = np.array(image, dtype=np.float32)

    # Normalize
    image = image / 255.0

    # Flatten to (1, 784)
    image = image.reshape(1, 784)

    return image
