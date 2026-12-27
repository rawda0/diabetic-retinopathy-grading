# Diabetic Retinopathy Severity Grading

**[Live Demo](https://rawda-retinopathy.streamlit.app)**

Grades retinal fundus photographs into five stages of diabetic retinopathy, using a CNN built from scratch and VGG16 transfer learning, with a Streamlit app for trying the final model.

> Course project (Neural Networks & Deep Learning). Not a medical device. Do not use it for diagnosis.

## Results on the held-out test set (1,864 images)

| Model | Accuracy | Macro F1 | Quadratic weighted kappa |
|---|---|---|---|
| Baseline CNN | 63.5% | 0.37 | 0.56 |
| VGG16, block 5 fine-tuned | **73.6%** | **0.55** | **0.73** |

Recall per grade (final model):

| No DR | Mild | Moderate | Severe | Proliferative |
|---|---|---|---|---|
| 85% | 6% | 71% | 46% | 64% |

## What the notebook covers
- Data inspection: missing values, duplicates, brightness outliers
- Batch, SGD and mini-batch gradient descent
- Underfitting, good fit and overfitting
- Dropout and early stopping
- Stratified 5-fold cross-validation
- Class weights, augmentation, larger images and transfer learning

## Dataset
[DDR dataset (Kaggle copy by mariaherrerot)](https://www.kaggle.com/datasets/mariaherrerot/ddrdataset). The images are not included in this repository.

## Run the notebook
Open `diabetic_retinopathy_grading.ipynb` on Google Colab or Kaggle with a GPU and run all cells. It saves the final model as `final_dr_cnn_B.keras`.

## Run the app
Put `final_dr_cnn_B.keras` next to `app.py`, then on Windows:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

The first run downloads the VGG16 ImageNet weights.

## Limitations
- Images are resized to 224x224, so tiny lesions are mostly lost and Mild DR is rarely detected.
- The classes are very imbalanced (Severe is about 2% of the data).
- There are no patient IDs, so images of one patient may appear in different splits.
- All images come from one source; there is no external test set.


