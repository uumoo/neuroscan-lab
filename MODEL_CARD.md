# Model card

## Summary

| | |
|---|---|
| Task | Sort one brain-MRI slice into glioma, meningioma, pituitary tumour or no tumour |
| Network | EfficientNetB0 pretrained on ImageNet, then fine-tuned |
| Input | One grayscale image, 224 × 224 |
| Output | One score per class, adding up to 100% |
| Data | [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar |
| Results | See [Results in the README](README.md#results) |

## Meant for

- Learning how image classifiers and heat maps work
- Classroom demonstrations
- Trying out how small image changes affect a model

## Not meant for

- Diagnosing, screening or advising any person
- Deciding whether a scan needs a doctor's attention
- Use in a hospital, clinic or medical product

No clinician has checked this model, and it has not been tested on patients.

## Known limits

- **Patients may overlap.** The images carry no patient IDs here, so slices from one patient may be in both training and test data. This can make the scores look better than they would be on new patients.
- **Near-copies can remain.** Only exact copies are removed.
- **One slice at a time.** A radiologist uses the whole scan, several scan types and the patient's history.
- **It always answers.** The model picks one of four classes even for a photo of something else. The app warns only about clearly coloured images.
- **The score is not a probability of being right.** It has not been calibrated.
- **It misses tumours.** On the test set it called 64 of 1,178 tumour scans (5.4%) "no tumour". See [Where the model fails](README.md#where-the-model-fails).
- **Groups were not compared.** Age, sex, scanner and hospital are not recorded, so differences between them are unknown.

## Privacy

The app has no code that saves uploaded images. If it is hosted online, uploads are still sent to that server, so never upload an image that can identify a patient.
