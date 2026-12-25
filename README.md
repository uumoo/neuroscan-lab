# NeuroScan Lab

An interactive brain-MRI classifier that shows what the model predicts, where it looks, and how easily it breaks.

> **For learning only.** This is not a medical device. Do not use it to diagnose anyone.

![Test scans and their Grad-CAM heat maps](docs/gradcam.png)

## What you can do

- **Explore a scan:** upload an MRI slice or pick a test sample, then change brightness, contrast, noise, blur and rotation. The prediction and heat map update as you go.
- **You vs the model:** guess the class of each scan and compare your score with the model's.
- **Model report:** see accuracy, macro F1, the confusion matrix, per-class scores and training curves.

## Results

<!-- RESULTS -->
Test accuracy **93.0%**, macro F1 **0.929**, on 1578 test images. Trained on 4505, validated on 793. Exact copies removed: 324.

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| glioma | 0.964 | 0.830 | 0.892 | 383 |
| meningioma | 0.934 | 0.894 | 0.913 | 395 |
| notumor | 0.862 | 0.998 | 0.925 | 400 |
| pituitary | 0.978 | 0.995 | 0.986 | 400 |
<!-- /RESULTS -->

## Run it

```bash
pip install -r requirements.txt
streamlit run neuroscan_lab.py
```

## Train it yourself

Open `NeuroScan_Lab_Colab.ipynb` in Google Colab with a GPU and run every cell, or train locally:

```bash
python neuroscan_lab.py train --data path/to/dataset
```

The dataset folder needs `Training/<class>/` and `Testing/<class>/`.

## How it works

1. Each image is cropped to the head, padded to a square and resized to 224 × 224. Training and the app use the same steps.
2. Exact copies are removed, including any training image that also appears in the test set.
3. 15% of the training images are held out for validation. The test set is used only once, for the final score.
4. An EfficientNetB0 pretrained on ImageNet gets a new top layer, then its last blocks are fine-tuned.
5. Grad-CAM shows which areas raised the score of a class.

## Limits

- The dataset combines public sources and has no patient IDs here, so slices from one patient may be in both training and test data. Real-world accuracy may be lower.
- Only exact copies are removed. Near-copies can remain.
- The percentage shown is the model's own score, not the chance that it is right.
- The model always picks one of its classes, even for an image that is not a brain MRI.
- Grad-CAM shows influence on the score. It does not outline a tumour.

## Credits

- Data: [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar, Kaggle.
- Method: Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.

Built by [Uma Datta](https://github.com/uumoo).
