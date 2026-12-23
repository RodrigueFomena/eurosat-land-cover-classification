# Land Cover Classification from Satellite Images (EuroSAT)

Recognizing forests, crops, rivers and cities in Sentinel-2 satellite images with Deep Learning.

This project compares a Convolutional Neural Network (CNN) trained from scratch with a pretrained ResNet-18 adapted through transfer learning, on the EuroSAT dataset. It follows the CRISP-DM methodology from problem definition to deployment, and interprets the results from a geoscience perspective.

<p align="center">
  <img src="assets/samples_per_class.png" alt="Sample EuroSAT images per class" width="55%">
</p>

## Overview

| | |
|---|---|
| **Problem** | Classify 64×64 pixel Sentinel-2 RGB images into 10 land cover classes |
| **Dataset** | [EuroSAT](https://github.com/phelber/eurosat): 27,000 images from 34 European countries, 10 m resolution |
| **Models** | A: simple CNN trained from scratch / B: ResNet-18 pretrained on ImageNet, fine-tuned |
| **Framework** | PyTorch |
| **Best result** | **97.70% test accuracy** with transfer learning (ResNet-18) |
| **Training** | Laptop CPU, about 1.5 hours in total (a few minutes on a GPU) |

## Motivation

The Sentinel-2 satellites of the European Copernicus programme image the entire land surface of the Earth about every five days. Classifying land cover automatically supports deforestation and urban growth monitoring, agricultural statistics, flood impact assessment and the update of land cover maps such as CORINE Land Cover.

The project also answers a practical question: how much does transfer learning help compared with a network trained from scratch, when the target images (satellite views) look nothing like the everyday photos the network was originally trained on?

## Dataset

| Class | Meaning |
|---|---|
| AnnualCrop | Annual crops (wheat, maize…) |
| Forest | Forest |
| HerbaceousVegetation | Natural herbaceous vegetation |
| Highway | Highways and major roads |
| Industrial | Industrial areas |
| Pasture | Pastures and meadows |
| PermanentCrop | Permanent crops (vineyards, orchards) |
| Residential | Residential areas |
| River | Rivers |
| SeaLake | Sea or lakes |

Each image covers about 640 m × 640 m on the ground. The dataset is downloaded automatically by `torchvision`. A data quality check over all 27,000 images found no unreadable, wrongly sized, non-RGB, blank or duplicate images.

<p align="center">
  <img src="assets/mean_color_per_class.png" alt="Mean colour per class" width="85%">
</p>

The exploratory analysis already hints at the main difficulty: water and forest are dark and distinctive, built-up areas are bright and grey, but the four vegetation classes share very similar mean colours.

## Methodology: CRISP-DM

```mermaid
flowchart LR
    A[1. Business<br>Understanding] --> B[2. Data<br>Understanding]
    B --> C[3. Data<br>Preparation]
    C --> D[4. Modeling]
    D --> E[5. Evaluation]
    E --> F[6. Deployment]
    E -.->|iterate| D
```

| Phase | What was done |
|---|---|
| **1. Business Understanding** | Defined the task (10-class classification) and success criteria: ≥ 85% for the simple CNN, ≥ 95% with transfer learning |
| **2. Data Understanding** | Explored samples, class balance and mean colour per class; ran a data quality check on all images |
| **3. Data Preparation** | Stratified 70 / 15 / 15 split (18,900 / 4,050 / 4,050 images), ImageNet normalization, data augmentation (flips, 90° rotations, brightness and contrast) |
| **4. Modeling** | Trained a 3-block CNN from scratch and fine-tuned a pretrained ResNet-18, both with early stopping |
| **5. Evaluation** | Compared test accuracy, analysed per-class metrics, the confusion matrix and misclassified images |
| **6. Deployment** | Saved the best model with its metadata and wrote a reusable top-3 prediction function |

### Models

<p align="center">
  <img src="assets/model_architectures.png" alt="Model architectures" width="95%">
</p>

- **Model A** is a compact CNN trained from scratch: three convolutional blocks (convolution, Batch Normalization, ReLU, MaxPooling) followed by a small classifier with Dropout.
- **Model B** reuses ResNet-18, a network pretrained on 1.2 million everyday photos (ImageNet). Its last layer is replaced by a new 10-class layer and the whole network is fine-tuned with a small learning rate, so it adapts its general visual knowledge (edges, textures, patterns) to satellite images instead of learning from zero.
- Both models are trained with cross-entropy loss, the Adam optimizer and early stopping on the validation loss.

### Data augmentation

Since satellite images have no natural orientation, rotations and flips are a natural form of data augmentation here:

<p align="center">
  <img src="assets/augmentation_examples.png" alt="Data augmentation examples" width="95%">
</p>

## Results

| Model | Parameters | Best epoch | Test accuracy | Target | Met |
|---|---|---|---|---|---|
| A: simple CNN (from scratch) | about 2.2 M | 3 of 6 | **79.90%** | ≥ 85% | No |
| B: ResNet-18 (transfer learning) | about 11.2 M | 9 of 10 | **97.70%** | ≥ 95% | Yes |

Transfer learning improves test accuracy by **17.8 percentage points**.

<p align="center">
  <img src="assets/model_comparison.png" alt="Model comparison" width="55%">
</p>

### Learning curves

<table>
<tr>
<td width="50%"><img src="assets/learning_curves_simple_cnn.png" alt="Learning curves of the simple CNN"></td>
<td width="50%"><img src="assets/learning_curves_resnet18.png" alt="Learning curves of ResNet-18"></td>
</tr>
<tr>
<td align="center"><i>Simple CNN: noisy validation loss, training stopped early</i></td>
<td align="center"><i>ResNet-18: smooth and steady improvement</i></td>
</tr>
</table>

**Why the simple CNN missed its target.** Its validation loss fluctuated strongly between epochs (0.60 at epoch 3, then 1.12 and 1.41), while the training loss kept decreasing. The model was still learning, not overfitting. With a patience of 3, early stopping treated these fluctuations as a plateau and stopped at epoch 6. A larger patience, more epochs and a learning rate scheduler would very likely close the gap. The takeaway: early stopping has to be tuned to how noisy the validation curve is.

### Confusion matrix (ResNet-18)

<p align="center">
  <img src="assets/confusion_matrix.png" alt="Confusion matrix" width="75%">
</p>

| Recognition rate | Classes |
|---|---|
| ≥ 99% | Industrial (99.5%), Forest (99.1%), Residential (99.1%) |
| 97 to 99% | SeaLake (98.9%), River (97.6%), AnnualCrop (97.3%), Highway (97.1%) |
| < 97% | HerbaceousVegetation (96.9%), Pasture (95.7%), PermanentCrop (94.9%) |

### Geographic interpretation of the errors

The best model makes 93 errors on 4,050 test images. The most frequent confusions are:

| True class | Predicted as | Images |
|---|---|---|
| HerbaceousVegetation | PermanentCrop | 8 |
| AnnualCrop | PermanentCrop | 8 |
| PermanentCrop | AnnualCrop | 7 |
| PermanentCrop | Pasture | 6 |
| River | Highway | 5 |
| SeaLake | AnnualCrop | 4 |

- **Vegetation and agriculture account for most errors.** In RGB, these surfaces share similar colours and textures, and their appearance changes with the seasons: the same wheat field is green in spring, golden in summer and brown after harvest.
- **River and Highway** are both linear features crossing the image; the shape alone is sometimes ambiguous.
- **SeaLake predicted as AnnualCrop** may correspond to small water bodies surrounded by fields, flooded fields or dark ploughed soil.
- **The geoscience-driven fix** would be to use all 13 Sentinel-2 bands. The near-infrared band separates vegetation types and water far better than RGB, and is the basis of the NDVI vegetation index.

<p align="center">
  <img src="assets/misclassified.png" alt="Misclassified examples" width="90%">
</p>

### Example predictions

<p align="center">
  <img src="assets/predictions_example.png" alt="Example predictions" width="85%">
</p>

## Getting started

### Run in the browser (recommended, free GPU)

Open the notebook in [Google Colab](https://colab.research.google.com/github/RodrigueFomena/eurosat-land-cover-classification/blob/master/notebooks/eurosat_land_cover_crisp_dm.ipynb), select *Runtime > Change runtime type > T4 GPU*, then *Runtime > Run all*.

### Run locally

Requirements: Python 3.13 (tested), PyTorch 2.6 or later, torchvision 0.21 or later.

```bash
# 1. Clone the repository
git clone https://github.com/RodrigueFomena/eurosat-land-cover-classification.git
cd eurosat-land-cover-classification

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# 3. Install the dependencies
pip install -r requirements.txt

# 4. Open the notebook
jupyter notebook notebooks/eurosat_land_cover_crisp_dm.ipynb
```

The EuroSAT dataset (about 94 MB) and the ResNet-18 weights (about 45 MB) are downloaded automatically on the first run. On a CPU, keep the computer from going to sleep during training.

## Project structure

```
eurosat-land-cover-classification/
├── notebooks/
│   └── eurosat_land_cover_crisp_dm.ipynb   # Full project, organized by CRISP-DM phase
├── assets/                                 # Architecture diagram and figures generated by the notebook
├── models/
│   └── eurosat_best_model.pt               # Best model (ResNet-18) with class names and normalization
├── requirements.txt
├── LICENSE
└── README.md
```

## Tech stack

| Purpose | Tools |
|---|---|
| Deep Learning | PyTorch, torchvision (ResNet-18, EuroSAT loader) |
| Data handling | NumPy, Pillow |
| Evaluation | scikit-learn |
| Visualization | Matplotlib |
| Environment | Python 3.13, Jupyter, PyCharm |

## Key learnings

- Transfer learning works remarkably well even across domains: a network pretrained on everyday photos reaches 97.7% on satellite images after a few epochs
- Early stopping is not a set-and-forget setting: with a noisy validation curve, a small patience stops training too early
- Domain knowledge matters for evaluation: most remaining errors are explained by spectral similarity and seasonality of vegetation, which points directly to a better input (multispectral bands) rather than a bigger network
- Data augmentation should match the domain: satellite images have no natural orientation, so 90° rotations and flips create realistic new examples
- A data quality check for images means looking for unreadable files, wrong sizes, blank images and duplicates, not missing values

## Next steps

- Second iteration of the simple CNN: larger patience, more epochs and a learning rate scheduler
- Multispectral input with all 13 Sentinel-2 bands (EuroSAT MS, via TorchGeo) and the NDVI
- Grad-CAM to visualize which image regions drive each prediction
- Apply the model to a full Sentinel-2 scene split into 64×64 tiles (for example around Lingen, Lower Saxony) to produce a land cover map, and compare it with CORINE Land Cover

## Acknowledgements

- EuroSAT dataset: P. Helber, B. Bischke, A. Dengel and D. Borth, "EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification", IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2019
- Sentinel-2 imagery: Copernicus programme of the European Union and the European Space Agency
- ResNet: K. He, X. Zhang, S. Ren and J. Sun, "Deep Residual Learning for Image Recognition", CVPR 2016
- The PyTorch and torchvision teams

## Author

**Rodrigue Ndountio Fomena**
Senior Data Analyst | M.Sc. Data Science | M.Sc. Geosciences
GitHub: [RodrigueFomena](https://github.com/RodrigueFomena)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
