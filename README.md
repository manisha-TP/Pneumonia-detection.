# Pneumonia-detection.

This project uses a CNN model to detect pneumonia from chest X-ray images.

## Setup

```bash
pip install tensorflow
```

## Train

Expected dataset layout:

```text
dataset/
  NORMAL/
  PNEUMONIA/
```

Run training:

```bash
python cnn_pneumonia_detector.py train --data-dir dataset --output-model pneumonia_cnn.keras
```

## Predict

```bash
python cnn_pneumonia_detector.py predict --model pneumonia_cnn.keras --image path/to/xray.jpeg
```
