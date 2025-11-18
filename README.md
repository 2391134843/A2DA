# A²DA: Alignment–Distillation Synergistic Data Augmentation for Multilingual KGC

This repository contains the implementation of our paper:

**“A²DA: Alignment–Distillation Synergistic Data Augmentation for Multilingual Knowledge Graph Completion”**

---

## Directory Structure

```
A2DA
├── datasetdbp5l/
├── datasetdepkg/
├── EPKG_DATA/
├── JMAC_DBPv1/
├── logging/
├── modules/
├── src/
├── README.md
├── requirements.txt
├── train.py
└── wiki-news-300d-1M.vec
```
## Dataset Preparation
Due to the large size of the multilingual datasets used in A²DA, they are stored externally on Google Drive.


Download all datasets from [Download all datasets from Google!](https://drive.google.com/file/d/1K5ThnEzwdKld9OJPe7hvlDgZrnJPbBq6/view?usp=sharing):

Please ensure that the downloaded dataset and embedding file conform to the above model evaluation architecture.

## Configure environment

```bash
conda create -n a2da python=3.9 -y
conda activate a2da
pip install -r requirements.txt

#Please refer to the requirements.txt file for the environment settings and install the CUDA version that matches your system.

pip install -r requirements.txt
```

## How to Run
To facilitate experiments, we provide a one-stop bash script for running the code.

```bash
chmod +x run.sh
bash run.sh
```


## 🤝 Connection
If you have any questions, please contact my email <linyuli@stu.pku.edu.cn> !