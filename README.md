# Human Activity Recognition Using Smartphone Accelerometer and Gyroscope Data Through Supervised Machine Learning

CS-471 Machine Learning semester project, Fall 2026, NUST SEECS (ML Group 2).

The project classifies six everyday activities (walking, walking upstairs, walking downstairs, sitting, standing and laying) from smartphone accelerometer and gyroscope data. It compares K-Nearest Neighbors, Logistic Regression, a Decision Tree and a small feedforward neural network on volunteers the models have never seen, and includes a Streamlit app to try the trained models.

Everything is in one file: `human_activity_recognition.py`.

## Dataset

[UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240) (UCI-HAR):

- 10,299 windows of 2.56 s from 30 volunteers aged 19 to 48, with a Samsung Galaxy S II worn at the waist
- 561 time- and frequency-domain features per window, already computed by the dataset authors
- 6 activity labels
- official split by volunteer: 7,352 training windows (21 volunteers) and 2,947 test windows (9 volunteers)

The dataset (about 270 MB unzipped) is not stored in this repository. The script downloads the 58 MB zip from UCI into `data/` and unzips it the first time it runs, so the first run needs an internet connection.

## How to run

Tested with Python 3.13 on Windows.

```
pip install -r requirements.txt
python human_activity_recognition.py
```

- If `models/` has no trained models, the script downloads the data, checks it, trains and evaluates all models, saves figures and metrics in `results/`, then opens the app in your browser.
- If trained models are already there (they are included in this repo), it skips training and opens the app straight away.
- `python human_activity_recognition.py train` retrains everything.
- Press Ctrl+C in the terminal to stop the app.

In the app you pick a model, then either choose a row from the test set (the app shows the predicted and actual activity with the probability for each class) or upload a CSV with the 561 feature columns. `results/sample_upload.csv` is a ready example.

## Method

- Data checks: shapes, row alignment, no missing or infinite values, no duplicate rows, and no volunteer in both train and test.
- The official volunteer split is kept, so the test score shows how the models do on new people. 4 of the 21 training volunteers are held out as a validation set.
- Features are standardized with a scaler fitted on the training data only (KNN, Logistic Regression and ANN). The Decision Tree uses the raw features.
- Models:
  - KNN: k = 5, Euclidean distance, equal votes
  - Logistic Regression: lbfgs, max_iter = 2000
  - Decision Tree: max_depth = 10
  - ANN: 561 → Dense(64, ReLU) → Dense(32, ReLU) → Dense(6, softmax), SGD with learning rate 0.01, batch size 32, 40 epochs
- No grid search. On the validation volunteers only, k = 3, 5, 7 and tree depth 5, 10, unlimited were compared one at a time (`results/validation_experiments.csv`).
- Optional parts: PCA to 2 components for a scatter plot, and K-Means with k = 6 on that 2D view.

## Results

Official test set (9 volunteers never used for training):

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | ROC-AUC (OvR, macro) |
|---|---|---|---|---|---|
| Logistic Regression | 0.9549 | 0.9580 | 0.9536 | 0.9548 | 0.9975 |
| ANN (561-64-32-6) | 0.9287 | 0.9311 | 0.9288 | 0.9295 | 0.9939 |
| KNN (k = 5) | 0.8802 | 0.8897 | 0.8746 | 0.8766 | 0.9754 |
| Decision Tree (depth 10) | 0.8626 | 0.8621 | 0.8588 | 0.8590 | 0.9255 |

![Model comparison](results/figures/model_comparison.png)

What the results show:

- Logistic Regression does best. The 561 features are already well designed, so a linear model separates the classes well.
- Sitting and standing are the pair every model confuses most. Sitting has the lowest recall for KNN (0.76), the Decision Tree (0.76) and Logistic Regression (0.87). Laying is close to perfect for all models.
- The ANN starts to overfit early: validation loss is lowest at epoch 5 (0.212) and rises to 0.288 by epoch 40 while training loss keeps falling.
- The tree overfits as it gets deeper: on the validation volunteers depth 5 scored a macro F1 of 0.857, depth 10 scored 0.824 and unlimited depth 0.814.
- PCA: the first component alone keeps 50.8% of the variance. K-Means on the 2D view splits static activities (sitting, standing, laying) from moving ones almost perfectly, but does not separate activities inside each group.

![Logistic Regression confusion matrix](results/figures/confusion_logistic_regression.png)

![ANN learning curves](results/figures/ann_learning_curves.png)

![PCA view of the test set](results/figures/pca_2d.png)

All figures, per-class reports and metrics are in `results/`.

## Repository contents

```
human_activity_recognition.py   the whole project: data, training, evaluation, plots and app
requirements.txt
models/                         trained models and the ANN scaler
results/                        metrics, classification reports, sample CSV for the app
results/figures/                plots
```

## Limitations

- Only 30 volunteers, one phone model and one body position (waist), recorded in a lab with a fixed activity protocol. Results may be lower for other phones, positions, people or real-life use.
- The models only know these six activities and will force any other movement into one of them.
- This is a coursework benchmark, not a medical or safety system.

## References

1. J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto and X. Parra, "Human Activity Recognition Using Smartphones," UCI Machine Learning Repository, 2013. https://doi.org/10.24432/C54S4K (CC BY 4.0)
2. D. Anguita, A. Ghio, L. Oneto, X. Parra and J. L. Reyes-Ortiz, "A Public Domain Dataset for Human Activity Recognition Using Smartphones," ESANN 2013, Bruges, Belgium.
3. A. Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd ed., O'Reilly, 2022.
