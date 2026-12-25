# How it works

Everything is in `neuroscan_lab.py`: image preparation, training, scoring and the app.

```mermaid
flowchart TD
    A[Training images] --> C[Crop, pad, resize to 224 x 224]
    B[Testing images] --> C
    C --> D[Remove exact copies]
    D --> E[Training 85%]
    D --> F[Validation 15%]
    D --> G[Test set]
    E --> H[Stage 1: train the new top layer]
    H --> I[Stage 2: fine-tune the last blocks]
    F --> H
    F --> I
    I --> J[Score once on the test set]
    G --> J
    J --> K[Saved model, report and samples]
    K --> L[Streamlit app]
```

## 1. Prepare the images

Each image is read in grayscale. The empty border is cropped, the image is padded to a square so that the head keeps its shape, and it is resized to 224 × 224. Training and the app call the same `preprocess` function, so the model sees images prepared the same way in both.

## 2. Keep the test fair

- Exact copies are found by comparing the prepared images.
- A training image that also appears in the test set is dropped from training.
- 15% of each class is held out for validation, which decides when to stop training.
- The test set is used only for the final score.

## 3. Train in two stages

The network is EfficientNetB0, pretrained on ImageNet, followed by average pooling, dropout (0.3) and one output layer.

| | Stage 1 | Stage 2 |
|---|---|---|
| What learns | The new output layer | The output layer and everything from block 6 on |
| Learning rate | 0.001 | 0.0001 |
| Maximum passes | 8 | 10 |

Batch normalisation layers stay frozen in both stages. Training stops early when validation loss has not improved for 3 passes, and the best weights are restored. Class weights stop larger classes from dominating.

Training images are randomly flipped left/right, rotated, zoomed, shifted and changed in brightness. Validation and test images are not.

## 4. Draw the heat map

Grad-CAM measures how strongly each feature map in the last convolutional layer affects the score of one class. It combines those maps into one picture and enlarges it to the image size. The map starts very small (7 × 7), so it shows a rough region, not an exact edge.

## 5. Files that training creates

| File | Contents |
|---|---|
| `model.keras` | The trained model |
| `report.json` | Scores, confusion matrix and training curves |
| `samples.npz` | Up to 10 test images per class for the app |

The app finds these files next to `neuroscan_lab.py` or in a folder called `neuroscan_model`.

## Main functions

| Function | Job |
|---|---|
| `preprocess` | Crop, pad and resize |
| `disturb` | Apply the stress-test sliders |
| `build_model` | Create the network |
| `load_split` | Load images and remove copies |
| `train` | Run both stages, score and save |
| `score` | Confusion matrix, precision, recall and F1 |
| `grad_cam` | Create the heat map |
| `app` | Draw the Streamlit page |
