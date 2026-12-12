# Part B1: contrastive losses in SimCLR

All accuracies are in percent, top-1 unless the column says top-5.
k-NN val picks the winner of each loss (bold). The linear probe and CIFAR-100 are measured for the winners only.

| loss | tuned value | batch | k-NN val | k-NN test | linear probe test | linear probe top-5 | CIFAR-100 k-NN test | CIFAR-100 linear probe test | CIFAR-100 linear probe top-5 |
|---|---|---|---|---|---|---|---|---|---|
| **NT-Xent** | **temperature 0.03** | **256** | **17.44** | **17.31** | **16.94** | **38.87** | **31.88** | **32.22** | **62.04** |
| NT-Xent | temperature 0.05 | 256 | 16.98 | 16.90 | - | - | - | - | - |
| NT-Xent | temperature 0.07 | 256 | 16.98 | 17.32 | 16.46 | 37.84 | 31.91 | 32.75 | 62.16 |
| NT-Xent | temperature 0.1 | 256 | 16.79 | 16.60 | - | - | - | - | - |
| NT-Xent | temperature 0.2 | 256 | 15.90 | 15.71 | - | - | - | - | - |
| NT-Xent | temperature 0.5 | 256 | 14.12 | 13.59 | - | - | - | - | - |
| NT-Xent | temperature 0.03 | 64 | 16.47 | 16.48 | - | - | - | - | - |
| DCL | temperature 0.03 | 256 | 17.05 | 16.70 | - | - | - | - | - |
| DCL | temperature 0.05 | 256 | 16.79 | 16.62 | - | - | - | - | - |
| **DCL** | **temperature 0.07** | **256** | **17.07** | **16.53** | **16.49** | **38.49** | **31.88** | **32.66** | **61.62** |
| DCL | temperature 0.1 | 256 | 16.56 | 16.37 | - | - | - | - | - |
| DCL | temperature 0.2 | 256 | 16.04 | 16.03 | - | - | - | - | - |
| DCL | temperature 0.5 | 256 | 13.85 | 14.21 | - | - | - | - | - |
| DCL | temperature 0.07 | 64 | 16.34 | 16.30 | - | - | - | - | - |
| **Triplet** | **margin 0.05** | **256** | **14.74** | **14.89** | **14.23** | **33.95** | **28.74** | **28.19** | **57.16** |
| Triplet | margin 0.1 | 256 | 14.58 | 15.23 | 13.58 | 32.83 | 28.87 | 28.54 | 57.30 |
| Triplet | margin 0.2 | 256 | 14.55 | 14.52 | - | - | - | - | - |
| Triplet | margin 0.4 | 256 | 14.23 | 14.10 | - | - | - | - | - |
| Triplet | margin 0.8 | 256 | 13.69 | 13.79 | - | - | - | - | - |
| Triplet | margin 0.05 | 64 | 13.83 | 13.72 | - | - | - | - | - |

## Embeddings of the validation split

z is the projector output (what the loss sees), h is the encoder output (what k-NN and the probe use).
Alignment and uniformity: lower is better. std is about 1 when every dimension is used, 0 after a collapse.

| loss | tuned value | batch | z alignment | z uniformity | z std | h alignment | h uniformity | h std |
|---|---|---|---|---|---|---|---|---|
| **NT-Xent** | **temperature 0.03** | **256** | **0.440** | **-1.996** | **0.717** | **0.776** | **-2.542** | **0.822** |
| NT-Xent | temperature 0.05 | 256 | 0.718 | -3.142 | 0.909 | 0.807 | -2.647 | 0.839 |
| NT-Xent | temperature 0.07 | 256 | 0.846 | -3.686 | 0.986 | 0.799 | -2.628 | 0.839 |
| NT-Xent | temperature 0.1 | 256 | 0.825 | -3.724 | 0.993 | 0.732 | -2.448 | 0.811 |
| NT-Xent | temperature 0.2 | 256 | 0.717 | -3.568 | 0.993 | 0.651 | -2.334 | 0.796 |
| NT-Xent | temperature 0.5 | 256 | 0.566 | -3.131 | 0.987 | 0.554 | -1.926 | 0.729 |
| NT-Xent | temperature 0.03 | 64 | 0.366 | -1.760 | 0.671 | 0.630 | -2.126 | 0.750 |
| DCL | temperature 0.03 | 256 | 1.024 | -3.838 | 0.994 | 0.826 | -2.699 | 0.847 |
| DCL | temperature 0.05 | 256 | 0.971 | -3.838 | 0.995 | 0.832 | -2.782 | 0.862 |
| **DCL** | **temperature 0.07** | **256** | **0.911** | **-3.803** | **0.994** | **0.800** | **-2.648** | **0.842** |
| DCL | temperature 0.1 | 256 | 0.838 | -3.769 | 0.996 | 0.680 | -2.296 | 0.786 |
| DCL | temperature 0.2 | 256 | 0.717 | -3.592 | 0.994 | 0.627 | -2.272 | 0.787 |
| DCL | temperature 0.5 | 256 | 0.572 | -3.132 | 0.990 | 0.527 | -1.882 | 0.719 |
| DCL | temperature 0.07 | 64 | 0.884 | -3.797 | 0.994 | 0.572 | -1.992 | 0.730 |
| **Triplet** | **margin 0.05** | **256** | **0.251** | **-1.242** | **0.560** | **0.747** | **-2.463** | **0.813** |
| Triplet | margin 0.1 | 256 | 0.501 | -2.347 | 0.786 | 0.730 | -2.394 | 0.803 |
| Triplet | margin 0.2 | 256 | 0.726 | -3.315 | 0.956 | 0.706 | -2.343 | 0.794 |
| Triplet | margin 0.4 | 256 | 0.681 | -3.398 | 0.986 | 0.684 | -2.331 | 0.798 |
| Triplet | margin 0.8 | 256 | 0.590 | -3.121 | 0.989 | 0.617 | -2.251 | 0.787 |
| Triplet | margin 0.05 | 64 | 0.231 | -1.205 | 0.549 | 0.659 | -2.272 | 0.779 |

# Part B2: augmentation ablation

Proxy runs with NT-Xent, 30 epochs, best first. Bold is the recipe that went to the full setting.

| augmentations | k-NN val | k-NN test | h alignment | h uniformity | h std |
|---|---|---|---|---|---|
| **crop + flip + color** | **20.45** | **19.82** | **0.662** | **-2.424** | **0.788** |
| crop + color | 19.24 | 18.33 | 0.657 | -2.511 | 0.813 |
| crop + flip + color + blur | 19.23 | 18.88 | 0.659 | -2.259 | 0.771 |
| crop + color + blur | 17.79 | 17.81 | 0.720 | -2.660 | 0.830 |
| crop + flip + color + gray | 17.69 | 17.67 | 0.748 | -2.531 | 0.823 |
| crop + flip + color + gray + blur | 17.44 | 17.31 | 0.776 | -2.542 | 0.822 |
| crop + gray | 16.75 | 16.62 | 0.458 | -2.628 | 0.836 |
| crop + color + gray | 16.62 | 16.62 | 0.700 | -2.501 | 0.815 |
| crop + flip | 14.15 | 14.07 | 0.194 | -2.465 | 0.824 |
| crop | 13.91 | 13.98 | 0.201 | -2.522 | 0.832 |
| crop + blur | 12.80 | 12.64 | 0.201 | -2.592 | 0.845 |
| flip | 6.91 | 6.35 | 0.023 | -2.534 | 0.828 |
| flip + blur | 6.91 | 7.03 | 0.028 | -2.685 | 0.864 |
| gray | 4.60 | 4.51 | 0.000 | -2.780 | 0.866 |
| blur | 4.51 | 4.27 | 0.007 | -2.437 | 0.799 |
| gray + blur | 4.40 | 4.46 | 0.003 | -2.859 | 0.875 |
| flip + gray | 3.36 | 3.28 | 0.031 | -2.699 | 0.856 |
| flip + color | 2.43 | 2.43 | 0.064 | -3.006 | 0.909 |
| color + blur | 2.38 | 2.34 | 0.053 | -3.359 | 0.970 |
| color | 1.59 | 1.31 | 0.057 | -3.256 | 0.939 |
| color + gray | 1.39 | 1.41 | 0.049 | -2.967 | 0.897 |

## Full setting

| run | loss | epochs | augmentations | k-NN test | linear probe test | linear probe top-5 | CIFAR-100 k-NN test | CIFAR-100 linear probe test | CIFAR-100 linear probe top-5 |
|---|---|---|---|---|---|---|---|---|---|
| b2_full_default | NT-Xent | 100 | crop + flip + color + gray + blur | 19.74 | 14.79 | 34.69 | 35.48 | 31.49 | 61.61 |
| b2_full_best | NT-Xent | 100 | crop + flip + color | 21.19 | 15.25 | 35.49 | 34.00 | 32.37 | 61.64 |
