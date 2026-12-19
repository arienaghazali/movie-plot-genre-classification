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

## Models Used

1. Logistic Regression – pretrained DistilBERT embeddings with Logistic Regression.
2. Support Vector Machine (SVM) – pretrained DistilBERT embeddings with LinearSVC.
3. DeBERTa – fine-tuned DeBERTa-v3-base for multilabel classification.
4. RoBERTa – fine-tuned RoBERTa-base for multilabel classification.
5. XLNet – fine-tuned XLNet-base-cased for multilabel classification.

## Text representation and model selection
DistilBERT frozen embeddings use 512-token adaptive windows, 64-token overlap, masked mean pooling and averaging across chunks. Logistic Regression uses independent label probabilities; Linear SVC uses maximum-margin label decisions. Both use binary relevance. DeBERTa, RoBERTa and XLNet are end-to-end multilabel classifiers with 256-token truncation: contextual representations from disentangled attention, optimized BERT pretraining and permutation language modeling, respectively. The original notebook cites Shaukat et al. (2025) and Kumar et al. (2023) as background; see its model-selection section and align with the group's literature review.

## Training and tuning
Classical grid: C = 0.01, 0.1, 1; class weight = None or balanced. Transformers: learning rates 2e-5 and 3e-5, one trial epoch each and one additional epoch for the selected trial. All models tune per-genre thresholds on the same validation partition. Original selected classical configurations: C=0.01, balanced. All three selected transformer learning rates: 3e-5.

## Results (original completed run)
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

## Cross-validation
Selected LR configuration: 3-fold multilabel stratified CV on the outer training partition; Macro F1 = 0.5855 ± 0.0044 at default thresholds. It is a fixed-configuration diagnostic, not nested CV of all five tuned pipelines.

## Limitations & Future Work

- **Class imbalance:** Drama and Comedy contain significantly more samples than Romance, Action and Thriller. Future work could explore weighted loss functions or multilabel resampling techniques.

- **Input length limitation:** DeBERTa, RoBERTa and XLNet process a maximum of 256 tokens, potentially losing important information from longer movie plots. Longer input sequences or chunk-based processing could improve text coverage.

- **Overlapping genres:** Some movie plots contain similar characteristics across multiple genres, making accurate classification challenging. Label correlation modelling could improve multilabel predictions.

- **Limited hyperparameter tuning:** Computational constraints restricted the number of parameter configurations and training epochs. Future experiments could explore a wider search space and longer fine-tuning.

- **Limited genre coverage:** Only five major genres were selected. Future work could extend the classification to additional movie genres.

- **Limited cross-validation:** Three-fold cross-validation was performed only on the selected Logistic Regression configuration. Future studies could apply cross-validation across all five models.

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

Required libraries are listed in [requirements.txt](requirements.txt).

The completed notebook with original results is also available in the [notebooks](notebooks/) folder.

## Results

The [results/](results/) folder contains model performance metrics, hyperparameter tuning results, per-genre F1-scores and cross-validation results extracted from the completed notebook.

All reported results are obtained from actual model training and evaluation. The original training outputs are preserved in the full notebook.
