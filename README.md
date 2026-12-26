# Fresh and Rotten Fruit Classification Using CNN

Digital Image Processing group project

| | |
|---|---|
| **Course** | Digital Image Processing Lab (CSE 440) |
| **Semester** | 7D CSE |
| **Submitted to** | Jannatul Naima |
| **Group members** | 1. Jahedul Islam (ID: 243001522E)<br>2. Mohammad Shahidul Islam Tanim (ID: 243002022E) |
| **Submission date** | 31/12/2026 |

## 1. Overview and objectives
This project trains a Convolutional Neural Network (CNN) to decide whether a photo of a fruit shows a **fresh** or a **rotten** fruit (binary image classification). Eight fruit types are mixed together inside the two classes.

Objectives:
- Select and document a balanced subset (1,000 images) of a public dataset
- Preprocess the images and apply data augmentation to training data only
- Train a CNN and evaluate it on images it has never seen
- Provide a small app where a user uploads a photo and gets a prediction with a confidence score

## 2. Dataset and citation
Sultana, N., Jahan, M., & Uddin, M. S. (2022). *Fresh and Rotten Fruits Dataset for Machine-Based Evaluation of Fruit Quality* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/bdd69gyhv8.1

| Item | Value |
|---|---|
| Source | Mendeley Data, https://data.mendeley.com/datasets/bdd69gyhv8/1 |
| Published | 8 April 2022, Version 1 |
| Institution | Jahangirnagar University |
| Licence | CC BY 4.0 |
| Content (per the authors) | 3,200 original images (fruit shops and real fields) and 12,335 augmented images |
| Fruit types | apple, banana, orange, grape, guava, jujube, pomegranate, strawberry |

Labels were assigned by the dataset authors with help from an agricultural domain expert. This project uses only a subset, with the changes listed under Preprocessing. The dataset itself is **not** included in this repository; download it from the link above.

### Selection method and class distribution
- Only the `Original Image` folders were used. The `Augmented Image` folders were excluded, so no augmented picture is counted as an independent sample.
- Scanned: 1,593 fresh + 1,600 rotten originals, after removing 7 duplicates (3,200 in total, matching the authors' count). No corrupted files and no images with conflicting labels were found.
- Selected: **500 fresh + 500 rotten = 1,000 images**, taken in turn from each fruit type (62 or 63 per fruit per class), random seed 42.
- Split (stratified by class and fruit): **700 training, 150 validation, 150 test**.
- All files are `.jpg`; original sizes range from 251 to 4,160 pixels wide and 358 to 4,160 pixels high.

Full counts: `results/dataset_summary.json`.

![Class distribution](results/class_distribution.png)
![Dataset samples](results/samples.png)

## 3. Technologies
Python 3.12, TensorFlow/Keras 2.22, OpenCV, NumPy, scikit-learn, Matplotlib, Streamlit. Training was done in Google Colab on a Tesla T4 GPU. The app was tested locally on Windows.

## 4. Folder structure
```
app.py             Streamlit prediction app
requirements.txt   Python libraries
src/
  config.py        shared settings and image decoding
  prepare_data.py  selection, cleaning, splitting, exploration
  data.py          loads the selected images
  train.py         CNN definition and training
  evaluate.py      test metrics, figures, README results
notebooks/         Colab notebook that runs the whole pipeline
models/            trained model (fruit_cnn.keras)
results/           metrics, graphs, confusion matrix, example images
docs/              project explanation and viva questions
```

## 5. Installation
Python 3.10–3.12 is recommended. On Windows, TensorFlow also needs the latest Microsoft Visual C++ Redistributable.
```
pip install -r requirements.txt
```

## 6. How to run
```
# 1. Download and extract the dataset (link above), then:
python src/prepare_data.py path/to/extracted_dataset
python src/train.py
python src/evaluate.py

# 2. Start the app (uses the trained model in models/)
python -m streamlit run app.py
```
To skip training, use the included `models/fruit_cnn.keras` and run only the app. The notebook `notebooks/train_colab.ipynb` runs the full pipeline in Google Colab.

## 7. Image preprocessing
1. Files that cannot be decoded are skipped.
2. Exact duplicates (file hash) and visually identical copies (image fingerprint) are removed.
3. Images are converted from BGR (OpenCV) to RGB.
4. All images are resized to 128 × 128 pixels, because the CNN needs a fixed input size.
5. Pixel values are scaled from 0–255 to 0–1 inside the model, so the app applies exactly the same steps.

## 8. Data augmentation
Random horizontal flip, rotation (up to about 8% of a full turn), zoom (15%), shift (10%) and contrast change (10%). These Keras layers run only while training; validation and test images are never modified, which prevents data leakage.

## 9. CNN architecture
Input 128×128×3 → augmentation → rescaling → four blocks of (3×3 convolution + ReLU + max pooling) with 32, 64, 128 and 128 filters → global average pooling → dropout 0.3 → dense 64 (ReLU) → 1 sigmoid output (probability of "rotten"). Total parameters: 249,153.

## 10. Training method
Adam optimiser (learning rate 0.001), binary cross-entropy loss, batch size 32, up to 60 epochs. Callbacks: learning-rate reduction when validation loss stalls, early stopping (patience 10), and saving the model with the lowest validation loss. Training ran all 60 epochs. The best validation loss (0.2095) came at epoch 55, and that model is the one saved and tested.

## 11. Evaluation results
<!-- RESULTS -->
**Test accuracy: 91.33%** on 150 unseen images (single run, single split).

```
              precision    recall  f1-score   support

       fresh     0.8875    0.9467    0.9161        75
      rotten     0.9429    0.8800    0.9103        75

    accuracy                         0.9133       150
   macro avg     0.9152    0.9133    0.9132       150
weighted avg     0.9152    0.9133    0.9132       150
```

Reading the matrix: 71 fresh and 66 rotten images were correct. 4 fresh images were called rotten, and 9 rotten images were called fresh.

| Fruit | Accuracy | Test images |
|---|---|---|
| apple | 100.0% | 19 |
| banana | 100.0% | 20 |
| grape | 77.8% | 18 |
| guava | 100.0% | 19 |
| jujube | 94.4% | 18 |
| orange | 77.8% | 18 |
| pomegranate | 85.0% | 20 |
| strawberry | 94.4% | 18 |
<!-- /RESULTS -->

**Interpretation.** Test accuracy (91.33%) matches validation accuracy (about 91%), and training accuracy stayed close to validation accuracy, so there is no sign of severe overfitting. The model made more errors on rotten fruit (9 called fresh) than on fresh fruit (4 called rotten); in a real sorting setting, spoiled fruit passing as fresh is the more serious mistake. Grape and orange were the weakest types in this test, but each fruit has only 18–20 test images (one image is about 5 points), so these per-fruit figures are rough.

## 12. Accuracy and loss graphs
![Accuracy curve](results/accuracy_curve.png)
![Loss curve](results/loss_curve.png)

## 13. Confusion matrix
![Confusion matrix](results/confusion_matrix.png)

## 14. Sample predictions
Random test predictions:

![Sample predictions](results/sample_predictions.png)

Correctly classified:

![Correct](results/correct.png)

Misclassified:

![Incorrect](results/incorrect.png)

## 15. Application screenshots
The Streamlit app lets the user upload an image, press **Classify**, and see the image, the prediction (Fresh or Rotten) and the confidence score.

![Fresh example](results/app_fresh.png)
![Rotten example](results/app_rotten.png)

### Informal test on outside photos
We also tried nine photos from the internet (not from the dataset) in the app. This is a small informal check, not a measured accuracy.

| # | Photo | True state | Prediction | Confidence | Result |
|---|---|---|---|---|---|
| 1 | Apples | Fresh | Fresh | 99.5% | Correct |
| 2 | Single decayed apple | Rotten | Rotten | 95.3% | Correct |
| 3 | Partly eaten apple core | Rotten | Fresh | 87.1% | **Wrong** |
| 4 | Bunch of bananas | Fresh | Fresh | 98.7% | Correct |
| 5 | Dark spoiled bananas | Rotten | Rotten | 64.3% | Correct |
| 6 | Peeled black banana | Rotten | Rotten | 81.2% | Correct |
| 7 | Strawberries | Fresh | Fresh | 100.0% | Correct |
| 8 | Strawberry with brown decayed patches | Rotten | Fresh | 98.3% | **Wrong** |
| 9 | Strawberry with mould | Rotten | Rotten | 90.2% | Correct |

**7 of 9 were correct.** Both mistakes were rotten fruit called Fresh with high confidence, the same kind of error seen in the test set (9 rotten images called fresh). Only apple, banana and strawberry were tried.

**Failure cases.** (1) A rotten, partly eaten apple core on a plain white background was classified as **Fresh with 87.1% confidence**. (2) A strawberry with brown, dried decayed patches was classified as **Fresh with 98.3% confidence**. In both photos much of the fruit is still bright red, so the model may rely heavily on colour rather than on local signs of decay (a possible explanation that we did not test). These examples show that a high confidence score does not guarantee a correct answer.

![Misclassified example](results/app_misclassified.png)

## 16. Limitations and future improvements
- Only 1,000 images and 8 fruit types; the model will still answer "fresh" or "rotten" for objects outside those types.
- Performance on photos unlike the dataset (different backgrounds, partial fruit, unusual lighting) is much weaker, as the failure case above shows. Only nine informal outside photos of three fruit types were checked (7 correct, 2 wrong), which is too few to claim an accuracy figure for outside images.
- The model may use background, lighting or colour instead of real signs of decay.
- Photos of the same fruit may fall in different splits, which could make the test score look better than reality.
- Results come from one run on one split with a small test set; a different split could change accuracy by a few points.
- The output is not a food-safety test.

Possible improvements: transfer learning from a pretrained network, more varied photos including outside sources, a split that keeps photos of the same fruit together, repeated runs or cross-validation, and Grad-CAM heatmaps to see what the model looks at.

## 17. References
- Sultana, N., Jahan, M., & Uddin, M. S. (2022). Fresh and Rotten Fruits Dataset for Machine-Based Evaluation of Fruit Quality (Version 1). Mendeley Data. https://doi.org/10.17632/bdd69gyhv8.1 (licence: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/)
- TensorFlow/Keras: https://www.tensorflow.org
- OpenCV: https://opencv.org
- scikit-learn: https://scikit-learn.org
- Streamlit: https://streamlit.io
