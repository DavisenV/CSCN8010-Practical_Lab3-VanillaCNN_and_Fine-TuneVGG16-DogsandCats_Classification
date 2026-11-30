# Practical Lab 3 – Vanilla CNN and Fine-Tuned VGG16 for Dogs vs Cats Classification

**Name:** Davisen Veerasamy
**Student ID:** 8899632
**Course:** CSCN8010

## About this project

This project trains two image classification models to tell **cats** and **dogs** apart, and compares how well they do:

1. **A vanilla CNN.** I built this convolutional neural network myself and trained it from scratch.
2. **A fine-tuned VGG16.** This model was already trained on ImageNet, and I fine-tuned it for cats vs dogs.

The goal is to show a common practice in deep learning: instead of starting from zero, take a model that already
learned something similar and **fine-tune** it for your own task.

## Results

Both models were tested on the same 2,000 test images (1,000 cats and 1,000 dogs). Neither model saw these images during training.

| Model | Test accuracy | Precision / Recall / F1 (avg) | Average Precision | Wrong predictions |
|---|---|---|---|---|
| Vanilla CNN | 79.2% | 0.79 | 0.875 | 416 / 2000 |
| Fine-tuned VGG16 | **97.5%** | **0.975** | **0.975** | **50 / 2000** |

**Key takeaways:**
- The fine-tuned VGG16 makes about **88% fewer mistakes** than the CNN built from scratch.
- With only 2,000 training images, a pre-trained model is much more effective than training from scratch.
- The CNN tends to call cats "dog" (cat recall 0.763 vs dog recall 0.821). VGG16 is balanced across both classes.
- Both models struggle with the same kinds of hard images: animals behind cage bars, tiny or far-away animals,
  several animals in one photo, and pictures with both a cat and a dog.

## Dataset

The data is the **Asirra / Kaggle Dogs vs Cats** dataset:
- [Kaggle competition](https://www.kaggle.com/c/dogs-vs-cats)
- [Dataset (Open Data license)](https://www.kaggle.com/datasets/biaiscience/dogs-vs-cats)

Only a subset of **5,000 images** (out of 25,000) is used:

| Split | Cats | Dogs | Total |
|---|---|---|---|
| Train | 1000 | 1000 | 2000 |
| Validation | 500 | 500 | 1000 |
| Test | 1000 | 1000 | 2000 |

The images are **not included in this repository** because the `data/` folder is in `.gitignore`.

## What's in the notebook

`main.ipynb` has the following sections:

1. **Setup:** imports and folder paths.
2. **Obtain the data:** creates the 5,000-image subset from the full Kaggle training set.
3. **EDA:** image counts, sample images, image sizes, color format and brightness, with insights.
4. **Load the data:** `image_dataset_from_directory` and data augmentation (flip, rotation, zoom).
5. **Model 1, vanilla CNN:** 5 convolution layers with dropout, trained with `ModelCheckpoint` and `EarlyStopping`.
6. **Model 2, fine-tuned VGG16:** first trains a new classifier on a frozen VGG16, then fine-tunes the last conv block with a small learning rate.
7. **Model comparison:** accuracy, confusion matrix, precision / recall / F1-score and the precision-recall curve.
8. **Failed predictions:** the images each model got most wrong, and the images both models got wrong.
9. **Conclusions.**

## Project structure

```
├── data/                          # not tracked by Git
│   ├── kaggle_dogs_vs_cats/
│   │   └── train/                 # full Kaggle training set (25,000 images)
│   └── kaggle_dogs_vs_cats_small/ # 5,000 image subset
│       ├── test/         (cat/, dog/)
│       ├── train/        (cat/, dog/)
│       └── validation/   (cat/, dog/)
├── docs/                          # project documentation and submission files
│   ├── CSCN8010-Practical Lab2–Vanilla CNN and Fine-Tune VGG16 - for Dogs and Cats Classification.docx
│   ├── CSCN8010-Practical Lab2–Vanilla CNN and Fine-Tune VGG16 - for Dogs and Cats Classification.pdf
│   ├── Practical Lab 3 - Instructions.docx
│   ├── Practical Lab 3 - Rubric.pdf
├── models/                        # saved models (not tracked, created when the notebook runs)
├── main.ipynb                     # the main notebook
├── pyproject.toml                 # project dependencies
├── README.md
├── requirements.txt               # project dependencies for pip
└── uv.lock
```

## How to run it

### 1. Clone the repository

```bash
git clone <https://github.com/DavisenV/CSCN8010-Practical_Lab3-VanillaCNN_and_Fine-TuneVGG16-DogsandCats_Classification.git>
cd CSCN8010-Practical_Lab3-VanillaCNN_and_Fine-TuneVGG16-DogsandCats_Classification
```

### 2. Install the packages

This project uses [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Or with pip:

```bash
pip install tensorflow matplotlib numpy scikit-learn pillow ipykernel
```

### 3. Get the data

1. Download the dataset from Kaggle (links above).
2. Extract `train.zip` into `data/kaggle_dogs_vs_cats/`, so the images are in `data/kaggle_dogs_vs_cats/train/`.
3. Run the notebook. The "Obtain the Data" cell creates the 5,000-image subset automatically.

### 4. Run the notebook

Open `main.ipynb` in VS Code or Jupyter, select the project's `.venv` as the kernel, and run the cells in order.

## Notes

- **Training time:** I trained both models on a CPU. Each CNN epoch took about 20–40 seconds, and VGG16 took a lot longer.
  A GPU makes training much faster.
- **Saved models:** the best version of each model is saved in the `models/` folder. This folder is not uploaded to
  GitHub because the fine-tuned VGG16 file is over 100 MB.
- **VGG16 weights:** the ImageNet weights (about 60 MB) download automatically the first time the notebook runs.

## References

- Chollet, F. *Deep Learning with Python*, 2nd edition, Chapter 8.
- CSCN8010 class notebooks 05A–05D.
- [Keras VGG16 documentation](https://keras.io/api/applications/vgg/)
- [Keras transfer learning guide](https://keras.io/guides/transfer_learning/)
