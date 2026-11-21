# 🌴 Date Fruit Classification Using Machine Learning

A machine learning project that recognizes the type of a date fruit from a single photo

We extract our own features from the images (shape, color and texture), compare different ML families, test deep learning approaches and provide a simple web app that can also learn from its mistakes

**Course:** CS 435 Machine Learning

**Team:** Rayda Almanie (441203198)

## Dataset

**Date Fruit Image Dataset in Controlled Environment** ([Kaggle](https://www.kaggle.com/wadhasnalhamdan/date-fruit-image-dataset-in-controlled-environment))

- 1658 high quality images of single dates on a light background
- 9 classes
- The notebook downloads the dataset automatically using `kagglehub`

| Class | Arabic | Images |
|---|---|---|
| Sokari | سكري | 264 |
| Meneifi | منيفي | 232 |
| Galaxy | جالكسي | 190 |
| Nabtat Ali | نبتة علي | 177 |
| Ajwa | عجوة | 175 |
| Shaishe | شيشي | 171 |
| Sugaey | صقعي | 168 |
| Rutab | رطب | 146 |
| Medjool | مجدول | 135 |

## Feature Extraction

Instead of using a ready feature table, we convert every image to numbers ourselves (`features.py`)

1. The image is resized and converted to grayscale
2. Otsu thresholding separates the date from the background
3. Morphological opening and closing clean the mask and the largest object is kept
4. 28 features are computed from the date area only

| Group | Features | Count |
|---|---|---|
| Shape | area, perimeter, major axis, minor axis, aspect ratio, eccentricity, roundness, convex area, solidity, extent, equivalent diameter | 11 |
| Color | mean and std of R, G, B, H, S, V inside the date | 12 |
| Texture (GLCM) | contrast, dissimilarity, homogeneity, energy, correlation | 5 |

## Data Preparation

- No missing values and no duplicated rows were found after extraction (the code still handles them)
- Outliers were checked with the IQR rule and kept because they are real dates with different sizes
- Missing values are filled with the median (fit on the training set only)
- Features are normalized with `StandardScaler`
- Stratified split: 80% training and 20% testing
- Exploration includes class distribution, sample images, segmentation check, descriptive statistics, correlation heatmap, boxplots per class and a PCA plot

## Models

Hyperparameters were selected with `GridSearchCV` (5 fold stratified cross validation, macro F1)

| Model | Family | Best parameters |
|---|---|---|
| Logistic Regression | Linear | C = 10 |
| KNN | Distance based | k = 5, weights = distance |
| Decision Tree | Tree based | max depth = 10, min samples split = 5 |
| Random Forest | Ensemble | 300 trees, no max depth |
| SVM | Kernel based | C = 10, gamma = 0.01 |
| MLP | Neural network (TensorFlow) | 128 and 64 neurons with dropout, early stopping |
| CNN | Deep learning (transfer learning) | MobileNetV2 pretrained on ImageNet with data augmentation |

The MLP is trained on our 28 features while the CNN learns directly from the images

## Results

Test set results (332 images)

| Model | Accuracy | Precision | Recall | F1 (macro) | Train time (s) |
|---|---|---|---|---|---|
| Logistic Regression | 0.946 | 0.952 | 0.944 | **0.947** | 3.3 |
| SVM | 0.943 | 0.952 | 0.943 | **0.947** | 9.6 |
| MLP | 0.934 | 0.939 | 0.932 | 0.935 | 18.8 |
| Random Forest | 0.907 | 0.913 | 0.903 | 0.906 | 31.4 |
| CNN (MobileNetV2) | 0.886 | 0.890 | 0.891 | 0.889 | 75.2 |
| KNN | 0.883 | 0.899 | 0.880 | 0.887 | 0.5 |
| Decision Tree | 0.819 | 0.822 | 0.819 | 0.815 | 1.7 |

- Ajwa was classified perfectly while Nabtat Ali and Sugaey were the hardest classes
- Visual explanations in the notebook: confusion matrices for every model, feature importance, training curves and a comparison chart

## Our Features vs Ready Made Features

To check the value of our own features we ran the same 5 models on features extracted automatically by a pretrained MobileNetV2 (1280 features per image, no training)

Same images, same split and same models, only the features are different

| Model | Our features (28) | MobileNetV2 features (1280) |
|---|---|---|
| Logistic Regression | 0.947 | **0.963** |
| KNN | **0.887** | 0.864 |
| Decision Tree | **0.815** | 0.629 |
| Random Forest | **0.906** | 0.898 |
| SVM | **0.947** | 0.938 |
| **Average** | **0.900** | 0.859 |

## Key Findings

- Our 28 simple features beat the 1280 ready made features on average and in 4 of 5 models
- The best single score came from the ready made features with Logistic Regression (0.963)
- The Decision Tree dropped a lot with the ready made features because they are many and not meaningful by themselves
- Logistic Regression gives almost the best result while being much faster than the deep learning models
- Our features are easy to understand (size, color and texture) which makes the model easier to explain

## Web App

A simple Streamlit app (`app.py`) in Arabic and English

- Upload a photo of one date and get its type with the confidence
- Shows the detected date mask
- If the confidence is below 60% it shows "Not sure" with the two closest types
- **Correct / Wrong buttons:** if the prediction is wrong you choose the right type and the model retrains itself on the original data plus all the corrections
- Feedback is saved in `feedback.csv` and the app shows how many answers it learned from

## How to Run

**Notebook (Google Colab recommended)**

1. Open `date_fruit_classification.ipynb` in Colab
2. Upload `features.py` to the Colab files
3. Set the runtime to T4 GPU
4. Run all cells (the dataset is downloaded automatically)

**Web app (local)**

```bash
pip install -r requirements.txt
streamlit run app.py
```

`date_model.pkl` and `date_features.csv` must be in the same folder as `app.py`

The model was saved with scikit-learn 1.6.1 so the same version is needed to load it

## Project Structure

| File | Description |
|---|---|
| `date_fruit_classification.ipynb` | Full pipeline with results |
| `features.py` | Image segmentation and feature extraction |
| `app.py` | Streamlit web app |
| `date_model.pkl` | Trained model with its imputer, scaler and label encoder |
| `date_features.csv` | Extracted features for all images |
| `requirements.txt` | Required libraries |
| `.streamlit/config.toml` | App theme |

## Limitations and Future Work

- The model works on one date on a light background, a group of dates in one photo is not supported
- New date types can only be added after collecting enough images (around 15 to 20 per type)
- Fine tuning more layers of the CNN could improve its result
- Collecting images in different lighting would make the model more robust

## References

- Alhamdan W and Howe J M (2021) Classification of date fruits in a controlled environment using Convolutional Neural Networks
- Sandler M et al (2018) MobileNetV2: Inverted Residuals and Linear Bottlenecks, CVPR
