# Binary Breast Tumor Image Classification

A PyTorch project comparing a custom convolutional neural network with a pretrained ResNeXt-50 model for classifying breast tumor images as benign or malignant. This project was created for educational and research purposes and is not intended for clinical use.

**Authors:** Johnny Tsai, Alvin Lee (CS 171, San Jose State University)

Developed in Google Colab using PyTorch and an NVIDIA T4 GPU.

**Final Report**: https://drive.google.com/file/d/1lcJFVPfIe5q6bJlADCAcFgeBmisktkTN/view?usp=sharing

**Presentation Slides**: https://drive.google.com/file/d/1ClSr0uyaZ5H7fqkO1t7nCQcl5rnt0J_A/view?usp=sharing

## Breast Cancer Multispectral Image Dataset

**Old URL**: https://www.kaggle.com/datasets/programmer3/breast-cancer-multispectral-image-dataset

> The images are not included in this repository to respect the dataset creator's decision to remove the dataset, and because its redistribution terms could not be confirmed.

The original dataset contains 10,000 balanced breast tumor images:

- 5,000 benign
- 5,000 malignant

To reduce training time, 3,000 images were randomly sampled without replacement (`1_sampling.ipynb`, kept for reference):

- 1,500 benign
- 1,500 malignant

The sample was randomly split, with a fixed seed, into:

- 70% training (2,100 images)
- 15% validation (450 images)
- 15% testing (450 images)

## Preprocessing

Images were prepared using a PyTorch pipeline that:

- Resized images to 224 × 224
- Converted images to tensors
- Normalized RGB channels using ResNeXt-50-compatible values

## Models

Custom CNN
 - Four convolutional layers with 3x3 kernel, ReLU activation, 1 pixel border padding, and 2x2 max pooling
 - A fully connected classification head with 25% dropout to reduce overfitting

ResNeXt-50
 - A pretrained ResNeXt-50 model with its pretrained weights frozen
 - Only a new classification head, with the same structure and 25% dropout as the custom CNN, was trained

## Training

Both models were trained using:

- Adam optimizer
- Cross-entropy loss
- Up to 10 epochs

The following hyperparameters were evaluated in a grid search:

- Batch sizes: 16 and 32
- Learning rates: 0.1, 0.01, and 0.001

For each model, the configuration and stopping epoch with the lowest validation loss were chosen:

| Model | Batch size | Learning rate | Stopping epoch |
|---|---:|---:|---:|
| Custom CNN | 16 | 0.001 | 5 |
| ResNeXt-50 | 32 | 0.001 | 6 |

## Results

| Model | Test Accuracy | F1 Score |
|---|---:|---:|
| Custom CNN | 89.11% | 88.19% |
| ResNeXt-50 | 97.11% | 97.10% |

ResNeXt-50 achieved the strongest performance, about 8 to 9 percentage points above the simpler custom CNN, which still reached close to 90% test accuracy.

A fixed random seed (0) is used for the data split and model training. Reruns should closely match these results, but may vary slightly due to GPU nondeterminism.

## Running the Code

The notebooks are shared with their saved outputs, so the method and results can be reviewed without running them. To run them on another benign/malignant image dataset:

1. **Sample locally.** Put the full dataset in `data/benign` and `data/malignant` next to the `code` folder, then run `1_sampling.ipynb` in Jupyter to create `samples/`. Sampling only copies files, so no GPU is needed.
2. **Upload the sample to Google Drive.** Zip `samples` and upload it to the top level of My Drive, then extract it so the folders are `MyDrive/samples/benign` and `MyDrive/samples/malignant`.
3. **Run the other notebooks in Google Colab** with a GPU runtime. `3_classification_model.ipynb` copies the sample from Drive to Colab's local disk before training, because reading thousands of small files directly from Drive is slow.

Expected folder structure:

```
samples/
  benign/
  malignant/
```

Results will differ from those reported here, since the models will be trained and tested on different images, and the hyperparameters were tuned for this project's sample.

## Limitations

- The classifier only distinguishes benign from malignant tumors.
- It does not detect whether an image contains a tumor.
- It does not identify cancer subtype or stage.
- According to the dataset author, the original images included visible, infrared, and thermal modalities, which could not be recovered after the author's preprocessing.
