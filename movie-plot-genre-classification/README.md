# Movie Plot Genre Classification

STINK3024 Machine Learning — Assignment 2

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

## Dataset and split
20,651 processed plots; drama, comedy, romance, action and thriller. Training: 11,574; validation: 2,866; test: 6,211. Validation is held out from the outer training partition. Identical plots are merged before splitting. See [data documentation](data/README.md).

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

## Limitations and conclusion
The original run shows competitive LR performance despite more expensive transformer training. Performance for romance and thriller remains relatively low. Data imbalance, noisy labels, overlapping genres, 256-token truncation, shared validation tuning and limited CV constrain interpretation. Future work: longer input coverage, better label handling and broader CV. Timings exclude shared embedding extraction for LR/SVC.

## Repository layout and running
- `notebooks/00_full_original_with_outputs.ipynb`: unchanged executed submission and historical evidence. Open it to see existing outputs without training.
- `01`: preprocessing and split; `02`: embeddings; `03–07`: one model each; `08`: comparison and selected-model CV.
- `notebooks/common.py`: shared configuration and utilities.
- `results/`: saved original metrics; `assets/figures/`: original figures.

For a new run, extract/clone the entire repository, install requirements, place the CSV in data/, use a GPU for notebooks 02 and 05–07, and execute 01–07 in order with the same project root. Each notebook has a PROJECT_ROOT setting; set it to the repository directory if needed. Local intermediate files are saved in .run_artifacts; do not upload them. On Colab, keep the same filesystem/runtime or copy that folder before switching sessions; isolated notebook uploads do not share data automatically. Notebook 08 displays recorded results by default; change RECOMPUTE to True only after a new complete run. New results are written separately. The split refactor has not been trained end to end; the original executed notebook remains authoritative.

## Contributors
Add approved group member names before submission.
