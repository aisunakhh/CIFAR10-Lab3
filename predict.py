from pathlib import Path
import json
import numpy as np
from PIL import Image
from tensorflow import keras

def predict(image_path):
    root = Path(__file__).resolve().parent
    with Image.open(image_path) as image:
        if image.size != (32, 32):
            raise ValueError("Expected a 32 by 32 pixel image")
        pixels = np.asarray(image.convert("RGB"))[None]
    model = keras.models.load_model(root / "model.keras", compile=False)
    labels = json.loads((root / "class_labels.json").read_text())
    return labels[str(int(model.predict(pixels, verbose=0).argmax()))]

if __name__ == "__main__":
    import sys
    print(predict(sys.argv[1]))
