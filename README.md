# Movie Plot Genre Classification

**Course:** STINK3024 – Machine Learning

**Academic Session:** Session I 2026/2027 (A261)

**Assignment:** Assignment 2 – Machine Learning Model Development

**Project Title:** Multilabel Movie Genre Classification Based on Movie Plot Summaries

## Prepared By

| Name | Matric No. |
|---|---|
| ARIENA SYAFIAH BINTI GHAZALI | 307093 |
| KHAIRINA SAFIAH BINTI ABD RAZAK | 306832 |
| OOI KHAR NEE | 307868 |

**Prepared For:** PROF. MADYA DR. FARZANA BINTI KABIR AHMAD

## Overview and problem statement
Predict one or more movie genres from textual plot summaries. A single movie may belong to multiple genres. Long plots, imbalanced labels and overlapping themes complicate the task.

## Objectives
- Prepare clean, multilabel movie plot data and create comparable splits.
- Evaluate classical classifiers with contextual representations and three fine-tuned transformers.
- Tune parameters and thresholds using validation data; compare held-out scores and validate the selected configuration.

## Workflow
```mermaid
flowchart TD
 A[Wikipedia Movie Plots] --> B[Clean and encode genres]
 B --> C[70:30 multilabel stratified split]
 C --> D[Train and validation]
 C --> T[Held-out test]
 D --> E[DistilBERT adaptive embeddings]
 D --> F[DeBERTa / RoBERTa / XLNet fine-tuning]
 E --> G[LR and Linear SVC]
 G --> H[Validation tuning and selection]
 F --> H
 H --> I[Test evaluation]
 T --> I
 H --> J[Selected-model 3-fold CV]
```

## Dataset

- **Source:** Wikipedia Movie Plots Dataset, file `wikimovieplots.csv`.
- **Size:** 34,886 original movie plots; 20,651 movie plots after preprocessing.
- **Input:** `Plot` — textual summaries of movie storylines.
- **Target:** `Genre` — multilabel classification of five genres: Drama, Comedy, Romance, Action and Thriller.

More details in [data/README.md](data/README.md).

## Text Representation

**DistilBERT Embedding (Logistic Regression and Linear SVC)**

- Pretrained DistilBERT model for contextual feature extraction.
- Adaptive chunking with a maximum window size of 512 tokens.
- 64-token overlap between consecutive chunks.
- Masked mean pooling and chunk averaging to produce fixed-length embeddings.
- Binary Relevance for independent multilabel genre classification.

**Transformer Fine-Tuning (DeBERTa, RoBERTa and XLNet)**

- End-to-end fine-tuning using pretrained transformer models.
- Maximum input length of 256 tokens.
- Multilabel classification using sigmoid activation and Binary Cross-Entropy loss.

## Model Selection

| Model | Approach | Justification |
|---|---|---|
| Logistic Regression | Linear classification | Efficient and suitable for high-dimensional DistilBERT embeddings. |
| Linear SVC | Maximum-margin classification | Effective for separating genre classes in high-dimensional feature spaces. |
| DeBERTa | Transformer fine-tuning | Uses disentangled attention to capture contextual relationships. |
| RoBERTa | Transformer fine-tuning | Uses optimized BERT pretraining to improve contextual text representation. |
| XLNet | Transformer fine-tuning | Uses permutation-based language modelling to capture contextual dependencies. |

## Training and Tuning

**Logistic Regression and Linear SVC**

- Hyperparameter search: Grid Search using a validation set.
- Regularization parameter (C): 0.01, 0.1 and 1.
- Class weight: None and Balanced.
- Best parameters: C = 0.01 and class weight = Balanced.

**DeBERTa, RoBERTa and XLNet**

- Learning rate candidates: 2e-5 and 3e-5.
- Batch size: 4.
- Gradient accumulation steps: 4.
- Training: One trial epoch per learning rate, followed by one additional epoch for the selected configuration.
- Best learning rate: 3e-5 for all three models.

Per-genre threshold tuning was applied using the
validation set to optimize Macro F1-score.

## Results
| Model | Hamming Accuracy | Exact Match | Macro F1 | Micro F1 | Macro ROC-AUC | Validation Macro F1 |
| --- | --- | --- | --- | --- | --- | --- |
| DistilBERT + Logistic Regression | 0.817 | 0.3941 | 0.6076 | 0.6639 | 0.8567 | 0.6109 |
| RoBERTa | 0.8231 | 0.4302 | 0.6105 | 0.6667 | 0.8599 | 0.6074 |
| XLNet | 0.8301 | 0.4573 | 0.6077 | 0.668 | 0.8552 | 0.6055 |
| DeBERTa | 0.8332 | 0.4735 | 0.6107 | 0.671 | 0.8581 | 0.6016 |
| DistilBERT + Linear SVC | 0.8141 | 0.393 | 0.5931 | 0.6544 | 0.8467 | 0.5957 |

Accuracy means Hamming accuracy; exact match requires every label to match. DeBERTa had the highest observed test Macro F1 and Micro F1, but LR was selected by validation Macro F1 (0.6109). No model was selected by test score.

![Model comparison](assets/figures/model_comparison.png)

### Per-genre F1
| Genre | DistilBERT + Logistic Regression | DistilBERT + Linear SVC | DeBERTa | RoBERTa | XLNet |
| --- | --- | --- | --- | --- | --- |
| drama | 0.7309 | 0.7307 | 0.7305 | 0.727 | 0.7306 |
| comedy | 0.7194 | 0.7131 | 0.729 | 0.7283 | 0.7193 |
| romance | 0.4899 | 0.4585 | 0.4941 | 0.4859 | 0.4806 |
| action | 0.6237 | 0.6073 | 0.6387 | 0.6241 | 0.6284 |
| thriller | 0.4742 | 0.4557 | 0.4613 | 0.487 | 0.4795 |

![Per-genre F1](assets/figures/per_genre_f1.png)

### ROC and confusion matrices
![ROC curves](assets/figures/roc_curves.png)

![Selected model confusion matrices](assets/figures/confusion_matrices.png)

### Learning Curves

Learning curves were generated for all five models to examine 
generalization performance, overfitting, underfitting and the effect 
of increasing training data.

- Logistic Regression and Linear SVC: 25%, 50%, 75% and 100% 
of training data.
- DeBERTa, RoBERTa and XLNet: 25%, 50% and 100% of training data.
- Transformer models were fine-tuned for one epoch per training 
subset to reduce computational costs.

![Learning Curves](assets/figures/learning_curves_all_models.png)

| Model | Training Macro F1 | Validation Macro F1 |
|---|---:|---:|
| Logistic Regression | 0.6315 | 0.5871 |
| Linear SVC | 0.6518 | 0.5771 |
| DeBERTa | 0.4859 | 0.4498 |
| RoBERTa | 0.5490 | 0.5079 |
| XLNet | 0.5934 | 0.5286 |

The table presents the scores obtained using 100% of the fitting 
partition. Logistic Regression and Linear SVC showed improved 
generalization as the training size increased. The transformer 
models showed increasing training and validation scores, suggesting 
potential benefits from additional training data and longer 
fine-tuning.

These learning curves use default classification thresholds and 
should not be interpreted as final tuned-model performance.

### SHAP Feature Importance Analysis

SHAP LinearExplainer was applied to the selected
DistilBERT + Logistic Regression configuration using
100 training samples as background data and 200 test
samples.

#### Global Feature Importance

![Global SHAP Feature Importance](assets/figures/shap_global_feature_importance.png)

Dimension 759 recorded the highest global mean absolute
SHAP value of 0.1139, followed by Dimension 390 (0.1020)
and Dimension 442 (0.0955).

#### Per-Genre Feature Importance

![Per-Genre SHAP Feature Importance](assets/figures/shap_feature_importance_by_genre.png)

The plots identify the ten most influential embedding
dimensions for each of the five movie genres.

Higher mean absolute SHAP values indicate greater
contributions to the model output. However, embedding
dimensions do not directly represent specific words
or semantic concepts.

## Cross-Validation

Three-fold multilabel stratified cross-validation was
performed on the selected Logistic Regression
configuration using the outer training partition
and default classification thresholds.

| Fold | Macro F1-score |
|---|---:|
| Fold 1 | 0.5820 |
| Fold 2 | 0.5904 |
| Fold 3 | 0.5840 |
| **Mean** | **0.5855** |
| Standard Deviation | 0.0044 |

The low standard deviation indicates relatively
consistent model performance across the three folds.

Cross-validation was limited to the selected model
due to computational constraints.

## Limitations & Future Work

- **Moderate model performance:** The five models achieved Macro F1-scores ranging from 59.31% to 61.07%, while Exact Match Accuracy ranged from 39.30% to 47.35%. This indicates that the models still struggle to predict all correct genres simultaneously.

- **Class imbalance:** Drama and Comedy have significantly more samples than other genres. Romance and Thriller recorded relatively low F1-scores across all models. Future work could explore weighted loss functions or multilabel resampling techniques.

- **Input length limitation:** DeBERTa, RoBERTa and XLNet are limited to 256 input tokens, potentially losing important information from longer movie plots. Longer input sequences or chunk-based processing could improve genre prediction.

- **Overlapping genres:** Movies may contain similar characteristics across multiple genres, making accurate classification challenging. Future work could explore label correlation modelling.

- **Computational constraints:** Limited computational resources restricted hyperparameter exploration and training epochs. More extensive tuning and longer fine-tuning could potentially improve model performance.

- **Limited genre coverage:** Only five major genres were selected for classification. Future studies could extend the dataset to include additional movie genres.

- **Limited cross-validation:** Three-fold cross-validation was performed only on the selected Logistic Regression configuration. Future work could apply cross-validation across all five models for a more comprehensive evaluation.

## How to Run

1. Download `wikimovieplots.csv` from the dataset source.
2. Download or clone the repository and open the notebooks in Google Colab.
3. Enable a **GPU runtime** for feature extraction and transformer fine-tuning.
4. Run the notebooks in order (01 → 08):
   - **01:** Data preprocessing and dataset splitting.
   - **02:** DistilBERT embedding extraction.
   - **03–04:** Logistic Regression and Linear SVC.
   - **05–07:** DeBERTa, RoBERTa and XLNet fine-tuning.
   - **08:** Model comparison and cross-validation.
5. Keep the same project directory and intermediate files throughout execution.

[Open in Google Colab](https://colab.research.google.com/github/arienaghazali/movie-plot-genre-classification/blob/main/notebooks/Assignment_2_ML_Movie_Plots.ipynb)
The completed experimental results can be viewed
directly on GitHub without retraining the models.

Required libraries are listed in [requirements.txt](requirements.txt).

## Notebooks

Notebook: [Assignment_2_ML_Movie_Plots.ipynb](notebooks/Assignment_2_ML_Movie_Plots.ipynb)

| # | Section | Description | Colab |
|---|---------|-------------|-------|
| 01 | [Environment and dataset](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=7f716ba8) | Imports, seeds, GPU check, dataset loading, cleaning and genre normalization | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=7f716ba8) |
| 02 | [Labels and data split](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=a0afd751) | Top-5 genres, duplicate merge, 70/30 multilabel stratified split with 20% validation holdout (56/14/30) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=a0afd751) |
| 03 | [Exploratory data analysis](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=2e094452&line=4&uniqifier=1) | Genre distribution, genres per movie, label co-occurrence heatmap, plot length | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=2e094452&line=4&uniqifier=1) |
| 04 | [Model selection](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=507f8ec2) | Five pipelines and the literature-based justification for each | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=507f8ec2) |
| 05 | [Training settings](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=dce48af1) | Transformer settings, shared validation tuning and common evaluation functions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=dce48af1) |
| 06 | [DistilBERT embeddings](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=e1b90dfe) | Frozen DistilBERT embeddings with 512-token adaptive windows and mean pooling | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=e1b90dfe) |
| 07 | [Logistic Regression and Linear SVC](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=734f8ce8) | Grid search over C and class weight, per-genre threshold tuning | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=734f8ce8) |
| 08 | [DeBERTa, RoBERTa and XLNet](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=44eecb95) | End-to-end fine-tuning with learning-rate search | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=44eecb95) |
| 09 | [Model comparison](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=896a3531) | Results table, tuning log, metric bar charts, per-genre F1 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=896a3531) |
| 10 | [ROC curves](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=4d6ba7a3) | Per-genre and micro-average ROC curves | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=4d6ba7a3) |
| 11 | [Confusion matrices](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=faa13a49) | Per-genre confusion matrices and classification report | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=faa13a49) |
| 12 | [Actual vs predicted genres](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=5dfa4cf2) | Side-by-side actual and predicted label sets on the test set | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=5dfa4cf2) |
| 13 | [Learning curves](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=AouadMvVLSym) | Learning curves using 25%, 50%, 75% and 100% of training data for Logistic Regression and Linear SVC,
and 25%, 50% and 100% for DeBERTa, RoBERTa and XLNet. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=AouadMvVLSym) |
| 14 | [SHAP feature importance](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=1H-0RckOpWB_) | Global and per-genre SHAP importance for Logistic Regression | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=1H-0RckOpWB_) |
| 15 | [Misclassification analysis](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=JSKJ51A4LymO) | False positives and false negatives per genre | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=JSKJ51A4LymO) |
| 16 | [Cross-validation](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=a99ae04e) | Three-fold iterative stratified CV of the selected model | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=a99ae04e) |
| 17 | [Export results](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=e249a942) | Comparison, per-genre F1, tuning log and CV tables as CSV | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=e249a942) |
| 18 | [Conclusion](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=d5ad3439) | Findings, limitations, challenges and future work | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FtbZ-_gqvjUO9GdcIocdQyQ7wdwf-PG1#scrollTo=d5ad3439) |

**Note:** 
The complete implementation is available in
[Assignment_2_ML_Movie_Plots.ipynb](notebooks/Assignment_2_ML_Movie_Plots.ipynb).

The notebook contains all training procedures, evaluation
metrics and visualizations from the completed experiment.
The existing results can be viewed directly on GitHub
without retraining the models.

## Output Files

The [results/](results/) folder contains model performance metrics, hyperparameter tuning results, per-genre F1-scores, cross-validation results, learning curve results, misclassification analysis and SHAP feature importance results extracted from the completed notebook.

All reported results are obtained from actual model training and evaluation. The original training outputs are preserved in the full notebook.
