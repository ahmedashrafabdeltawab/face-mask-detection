# 😷 Face Mask Detection (MobileNetV2 Transfer Learning)

![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-FF6F00?logo=tensorflow&logoColor=white)
![MobileNetV2](https://img.shields.io/badge/MobileNetV2-transfer%20learning-4285F4)
![OpenCV](https://img.shields.io/badge/OpenCV-face%20detection-5C3EE8?logo=opencv&logoColor=white)
![Test accuracy](https://img.shields.io/badge/test%20accuracy-99.29%25-brightgreen)

A real-time **mask / no-mask classifier**. MobileNetV2 (ImageNet) is fine-tuned on the Face Mask 12K dataset, and an OpenCV face detector feeds it face crops from images or a webcam.

## Results on the held-out test set

| Metric | Value |
|---|---|
| **Test accuracy** | **99.29 %** (992 images never used in training) |
| Macro F1 | 0.9929 |
| WithMask: precision / recall | 0.9958 / 0.9896 |
| WithoutMask: precision / recall | 0.9902 / 0.9961 |
| Best validation accuracy | 0.9987 |
| Training time | 5.3 min on a laptop CPU (TensorFlow 2.20) |

All numbers come from [`results/metrics.json`](results/metrics.json), written by `src/train.py`.

<p align="center">
  <img src="results/training_curves.png" width="62%" alt="Training curves"/>
  <img src="results/confusion_matrix.png" width="34%" alt="Confusion matrix"/>
</p>
<p align="center"><img src="results/sample_predictions.png" width="95%" alt="Sample test predictions"/></p>
<p align="center"><sub>Random test images: T = true label, P = predicted (green = correct).</sub></p>

## Method

```
image ─► augmentation (flip, rotate, zoom) ─► MobileNetV2 preprocess ─► MobileNetV2 backbone (ImageNet)
      ─► GlobalAveragePooling ─► Dropout 0.3 ─► Dense softmax (WithMask / WithoutMask)
```

1. **Stage 1:** backbone frozen, head trained for 5 epochs (Adam 1e-3).
2. **Stage 2:** top 30 backbone layers unfrozen and fine-tuned for 3 epochs (Adam 1e-5).
3. **Inference:** Haar-cascade face detection, then each face crop is classified.

## Dataset

[Face Mask 12K](https://www.kaggle.com/datasets/ashishjangra27/face-mask-12k-images-dataset), via the [Hugging Face mirror](https://huggingface.co/datasets/DamarJati/Face-Mask-Detection): 10,000 train / 800 validation / 992 test images, balanced across two classes. The data is not stored in this repo.

## Usage

```bash
pip install -r requirements.txt

# reproduce training + evaluation (writes everything into results/)
python src/train.py --data path/to/Dataset --out results

# predict
python src/predict.py --image photo.jpg
python src/predict.py --webcam
```

The trained model (`results/face_mask_mobilenetv2.keras`, 21 MB) is included.

## Limitations

The dataset's faces are mostly frontal and well lit. Expect lower accuracy on side profiles, occlusions and incorrectly worn masks (a "mask below nose" class would be a natural extension).

## Author

**Ahmed Ashraf AbdelTawab**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/ahmed-ashraf-aa00b5304) · [Kaggle](https://www.kaggle.com/ahmedashraf299)

MIT License.
