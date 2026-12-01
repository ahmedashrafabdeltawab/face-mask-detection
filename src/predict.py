"""Mask / no-mask prediction for images or a live webcam.

Faces are located with OpenCV's Haar cascade, then each face crop is classified by the trained MobileNetV2.
usage: python src/predict.py --image photo.jpg
       python src/predict.py --webcam
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
MODEL = tf.keras.models.load_model(ROOT / "results" / "face_mask_mobilenetv2.keras")
CLASSES = json.loads((ROOT / "results" / "class_names.json").read_text())
FACES = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def annotate(frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    boxes = FACES.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(boxes) == 0:  # no face found: classify the whole frame
        boxes = [(0, 0, frame_bgr.shape[1], frame_bgr.shape[0])]
    for x, y, w, h in boxes:
        crop = cv2.cvtColor(frame_bgr[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
        probs = MODEL.predict(cv2.resize(crop, (128, 128))[None].astype("float32"), verbose=0)[0]
        label = CLASSES[int(probs.argmax())]
        color = (0, 180, 0) if label == "WithMask" else (0, 0, 220)
        cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame_bgr, f"{label} {probs.max():.0%}", (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame_bgr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--webcam", action="store_true")
    args = ap.parse_args()
    if args.image:
        out = annotate(cv2.imread(args.image))
        dest = Path(args.image).with_name(Path(args.image).stem + "_pred.jpg")
        cv2.imwrite(str(dest), out)
        print("saved", dest)
    elif args.webcam:
        cap = cv2.VideoCapture(0)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow("Face mask detection (q to quit)", annotate(frame))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
