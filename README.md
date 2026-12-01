# Pneumonia Classification on Chest X-Rays (PneumoniaMNIST)

This project trains a convolutional neural network to classify chest X-rays from PneumoniaMNIST as normal or pneumonia. It explores how well a small convolutional neural network can detect pneumonia.

## Data

PneumoniaMNIST from [MedMNIST](https://medmnist.com/): 28x28 grayscale chest X-rays labeled normal or pneumonia, with predefined train, validation and test splits.

## Model

The architecture is LeNet-5-style, following Andrew Ng's CNN example (C4W1L10). It first scans each X-ray with small filters to pick up patterns, shrinking the image as it goes. It then combines those patterns into a single score for whether the X-ray shows pneumonia. The model learned from the training images over 10 full passes, adjusting itself to reduce its mistakes.The final version also weights the loss by class balance (see the experiment below).

## Baseline results (test set)

|                    | Predicted Normal | Predicted Pneumonia |
|--------------------|------------------|---------------------|
| **True Normal**    | 158              | 76                  |
| **True Pneumonia** | 13               | 377                 |

Validation accuracy was 95.0%, but test accuracy was 85.7% (89 mistakes out of 624). The model caught 96.7% of pneumonia cases but correctly identified only 67.5% of normal X-rays, mostly because of false positives. This was initially surprising, since an AUC of 0.938 suggests the model separates the classes fairly well.

## Experiment: weighted loss

I noticed about 74% of the training images are pneumonia, so I weighted the loss (`pos_weight = 1214 / 3494 = 0.347`) to test whether class imbalance explained the false positives. The model, seed, optimizer and epochs all stayed the same.

|                          | Baseline | Weighted loss |
|--------------------------|----------|---------------|
| Validation normal recall | 0.911    | 0.933         |
| Validation macro F1      | 0.935    | 0.939         |
| Test false positives     | 76       | 72            |
| Test normal recall       | 67.5%    | 69.2%         |
| Test accuracy            | 0.857    | 0.864         |

The effect was small, and likely negligible, with only 3 more normal validation images correct and 4 fewer test false positives from a single run. Class imbalance does not appear to be the main cause of the false positives and the gap between validation and test normal recall (93% vs 69%) is likely coming from another source. This is something to continue investigating in the future at another time.

## How to run

Open `hw05.ipynb` in Google Colab, select a T4 GPU, then choose Runtime \> Run all.

[Open the notebook in Colab](https://colab.research.google.com/drive/1knrBUknZIyJcfFNYGjht5jmL_cPA39dG)

## Sources

### Dataset

-   Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., & Ni, B. (2023). MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data, 10*(1), 41. <https://doi.org/10.1038/s41597-022-01721-8>
-   Kermany, D. S., Goldbaum, M., Cai, W., Valentim, C. C. S., Liang, H., Baxter, S. L., McKeown, A., Yang, G., Wu, X., Yan, F., Dong, J., Prasadha, M. K., Pei, J., Ting, M. Y. L., Zhu, J., Li, C., Hewett, S., Dong, J., Ziyar, I., ... Zhang, K. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell, 172*(5), 1122-1131.e9. <https://doi.org/10.1016/j.cell.2018.02.010>

### Model architecture

-   Ng, A. (2017, November 7). *C4W1L08 Simple convolutional network example* [Video]. YouTube. <https://www.youtube.com/watch?v=3PyJA9AfwSk>
-   Ng, A. (2017, November 7). *C4W1L09 Pooling layers* [Video]. YouTube. <https://www.youtube.com/watch?v=8oOgPUO-TBY>
-   Ng, A. (2017, November 7). *C4W1L10 CNN example* [Video]. YouTube. <https://www.youtube.com/watch?v=bXJx7y51cl0>

### Training and evaluation

-   Schwessinger, R. (2019). *Tutorial - Deep learning for genomics* [Jupyter notebook]. GitHub. <https://github.com/rschwess/tutorial_dl_for_genomics>
-   Shi, R. (I.). (2022). *CSC 413 2022 tutorial 7: RNNs / LSTMs* [Jupyter notebook]. University of Toronto. <https://colab.research.google.com/drive/1lv41hdSfdNj_LzlCvQbNNrFMfSeIKcFv>

### Git workflow

-   Perez-Riverol, Y., Gatto, L., Wang, R., Sachsenberg, T., Uszkoreit, J., Leprevost, F. d. V., et al. (2016). Ten simple rules for taking advantage of Git and GitHub. *PLOS Computational Biology, 12*(7), e1004947. <https://doi.org/10.1371/journal.pcbi.1004947>

### AI Disclaimer

Claude Sonnet 5.5 (Anthropic, <https://claude.ai>, accessed November 27, 2026) helped troubleshoot code, format parts of this README, and clarify course concepts.
