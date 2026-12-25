# User guide

NeuroScan Lab has three tabs. It is for learning only and must not be used to diagnose anyone.

## Start the app

```bash
pip install -r requirements.txt
python -m streamlit run neuroscan_lab.py
```

Open http://localhost:8501 if the browser does not open by itself. Press `Ctrl + C` in the terminal to stop.

## Explore a scan

1. Choose **Test sample** and move the slider, or choose **Upload** and add a JPG, PNG or BMP image of one MRI slice.
2. Read the prediction and the score for each class.
3. Look at the heat map. Red areas raised the score of the chosen class the most.
4. Change the class under **Show the areas that supported** to see what counts towards another answer.

Do not upload scans that show a patient's name or ID.

### Stress test

| Control | Range | What it imitates |
|---|---|---|
| Brightness | -100 to 100 | Different display or export settings |
| Contrast | 0.3 to 2.0 | A flat or harsh image |
| Noise | 0 to 60 | A grainy scan |
| Blur | 0 to 8 | Movement or low resolution |
| Rotation | -90° to 90° | A tilted head or image |
| Mirror | on or off | A left/right flip |

The app shows how far the top score moved from the original image. A red message appears if your changes flipped the answer.

**Try this:** pick a sample the model gets right, then raise one slider slowly. Note the value at which the answer flips, and compare it with other samples.

## You vs the model

Guess the class of each scan before the app shows the label and the model's answer. The score counts correct answers for you and for the model. The order is random each time you start.

## Model report

| Item | Meaning |
|---|---|
| Test accuracy | Share of test images the model got right |
| Macro F1 | Average F1 over the classes, each class counting equally |
| Confusion matrix | Rows are true labels and columns are predictions |
| Precision | Of the images given this label, how many were right |
| Recall | Of the images that truly have this label, how many were found |
| Training curves | Accuracy after each training pass, on training and validation images |

To find missed tumours, read the `notumor` column in the tumour rows. Each number there is a tumour scan that the model called "no tumour".
