import os
import sys
import numpy as np
import tensorflow as tf

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "cats_dogs_best.keras")
IMG_SIZE = (160, 160)


def main():
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        return

    img_path = sys.argv[1]
    if not os.path.exists(img_path):
        print("Image not found:", img_path)
        return

    if not os.path.exists(MODEL_PATH):
        print("Model not found:", MODEL_PATH)
        return

    model = tf.keras.models.load_model(MODEL_PATH)

    img = tf.keras.utils.load_img(img_path, target_size=IMG_SIZE)
    x = tf.keras.utils.img_to_array(img)
    x = np.expand_dims(x, axis=0)

    # Model already applies MobileNetV2 preprocess_input inside train.py
    dog_prob = float(model.predict(x, verbose=0)[0][0])
    cat_prob = 1.0 - dog_prob

    label = "dogs" if dog_prob > 0.5 else "cats"
    print(f"Prediction: {label}")
    print(f"cats={cat_prob:.4f} | dogs={dog_prob:.4f}")


if __name__ == "__main__":
    main()
