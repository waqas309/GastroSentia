# GastroSentia

### An Explainable Restaurant Review Sentiment and Aspect Analysis System

GastroSentia is a machine learning project that analyzes restaurant customer reviews. It predicts the overall sentiment of a review, identifies sentiment toward individual restaurant aspects, and explains model predictions using LIME.

## Project Features

- Overall sentiment classification: Positive, Neutral, and Negative.
- Comparison of VADER, Multinomial Naive Bayes, Logistic Regression, and Linear SVM.
- Aspect-based sentiment analysis for Food, Service, Price, Ambience, and Location.
- LIME explanations for Logistic Regression predictions.
- Interactive Streamlit dashboard.
- Model evaluation and error analysis.

## Dataset

**Source:** [Yelp Open Dataset](https://business.yelp.com/data/resources/open-dataset/)

The project uses Yelp restaurant business information and customer reviews.

The original dataset is provided in JSON format. Restaurant businesses were identified using the Restaurants category, and their reviews were selected using business IDs.

The project uses a 5% sample of restaurant reviews:

- Restaurant businesses identified: 52,268
- Restaurant reviews identified: 4,724,471
- Sampled reviews: 236,224
- Reviews remaining after cleaning: 236,214

The original Yelp JSON files and large converted CSV files are not included in this repository because of their size. Download the dataset from the official Yelp source and follow the data preparation notebook.

### Sentiment Labels

Yelp star ratings were converted into sentiment labels:

| Star Rating | Sentiment |
|---|---|
| 1–2 stars | Negative |
| 3 stars | Neutral |
| 4–5 stars | Positive |

These star ratings are used as proxy labels for supervised learning.

## Data Processing

The review text is cleaned before model training. The preprocessing includes:

- Lowercase conversion
- HTML and URL removal
- Unwanted punctuation and symbol removal
- Extra whitespace removal

The cleaned reviews are converted into numerical features using TF-IDF.

### TF-IDF Configuration

- Maximum features: 50,000
- N-gram range: (1, 2)
- Minimum document frequency: 3
- Maximum document frequency: 0.95
- Sublinear TF: True

The dataset was divided into 80% training data and 20% testing data using stratified sampling.

## Machine Learning Models

The following approaches were evaluated:

1. **VADER:** Lexicon and rule-based sentiment baseline.
2. **Multinomial Naive Bayes:** Probabilistic text classification.
3. **Logistic Regression:** Supervised multiclass sentiment classification.
4. **Linear SVM:** Linear support vector machine for text classification.

Class balancing was used in Logistic Regression and Linear SVM to address class imbalance.

## Model Evaluation

The final comparison was performed on the same 5,000 held-out reviews.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| VADER | 76.70% | 57.31% | 48.77% | 49.30% |
| Naive Bayes | 85.00% | 74.07% | 65.60% | 66.51% |
| Logistic Regression | 84.64% | 74.27% | 78.91% | 75.79% |
| Linear SVM | 86.22% | 74.46% | 75.27% | 74.86% |

Linear SVM achieved the highest accuracy, while Logistic Regression achieved the highest Macro F1-score and Macro Recall.

Logistic Regression was selected for the dashboard because of its balanced performance across sentiment classes and its probability output, which is used for the LIME explanation workflow.

## Aspect-Based Sentiment Analysis

GastroSentia identifies five restaurant aspects:

- Food
- Service
- Price
- Ambience
- Location

Aspect detection uses predefined keyword dictionaries. VADER estimates sentiment for the relevant review text.

**Important:** Aspect analysis is a keyword-based, VADER-scored heuristic approach. It is not a separately trained supervised aspect-based sentiment classification model.

## Explainable AI

LIME (Local Interpretable Model-agnostic Explanations) is used to explain individual Logistic Regression predictions.

It highlights words that contribute toward or against the selected sentiment prediction. These explanations are local to the individual review.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF
- VADER Sentiment
- LIME
- Matplotlib
- Streamlit
- Joblib
- Jupyter Notebook

## Project Structure

```text
GastroSentia/
|
|-- 1Dataset_preperation.ipynb
|-- 2TFIDF_and_Model_Training.ipynb
|-- 3VADER_Baseline.ipynb
|-- 4Aspect_Based_Analysis.ipynb
|-- 5Explainable_AI_LIME.ipynb
|-- 6Final_Model_Evaluation.ipynb
|-- 7Error_Analysis.ipynb
|-- Dashboard.ipynb
|
|-- app.py
|-- check_dataset.py
|-- prepare_dataset.py
|-- requirements.txt
|-- README.md
|
|-- Models/
|   |-- gastrosentia_models.joblib
|
|-- Results/
|   |-- Model comparison
|   |-- Classification reports
|   |-- Confusion matrices
|   |-- LIME explanation
|   |-- Aspect sentiment percentages
|   |-- Error analysis
|
|-- Converted/       (not included)
|-- yelp_datset/     (not included)


