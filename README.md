# CSA3007 Deep Learning Lab Record

Saksham Singh, 24BAI10949, VIT Bhopal.

Repository: https://github.com/demon6424/csa3007-deep-learning-lab

Five artificial neural network (ANN) experiments built with Keras 3 on TensorFlow 2.
Each folder holds an executed notebook, `metrics.json` and print-ready screenshots.
The full lab record is [report/CSA3007_Lab_Record.pdf](report/CSA3007_Lab_Record.pdf).

## Results (test set)

| Exp | Folder | Task and dataset | Parameters | Test result |
|---|---|---|---|---|
| 1 | `exp1_mnist_digits` | Digit recognition, MNIST | 570,506 | Accuracy 98.42% |
| 2 | `exp2_sms_spam` | Spam detection, SMS Spam Collection (TF-IDF) | 2,593,281 | Accuracy 99.19%, spam precision 99.30%, spam recall 94.63%, AUC 0.9917 (threshold 0.68, chosen on validation) |
| 3 | `exp3_house_price` | House price regression, California Housing | 43,521 | MAE $32,769, RMSE $48,155, R² 0.8246 |
| 4 | `exp4_iris_flowers` | Flower classification, Iris (30 test samples) | 2,499 | Accuracy 93.33% (28 of 30) |
| 5 | `exp5_hyperparameters` | Hidden layer and hyperparameter study, Breast Cancer Wisconsin | 2,081 (best) | Best config C10: accuracy 97.37% |

Exp 5 verdicts: overfit C1, C3, C4, C5, C6; underfit C2, C8; good fit C7, C9, C10, C11. C11 (the baseline plus dropout 0.5) shows dropout turning the overfit baseline into a good fit.

## How to run

Python 3.12 is needed (TensorFlow does not support newer versions yet).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The notebooks read data from `data/` (not in the repo). Download it once:

- `data/mnist.npz` from https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
- `data/sms_spam/SMSSpamCollection` from https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip
- California Housing: `python -c "from sklearn.datasets import fetch_california_housing as f; f(data_home='data')"`
- Iris and Breast Cancer ship with scikit-learn.

Run a notebook from its folder, for example:

```bash
cd exp1_mnist_digits
jupyter nbconvert --to notebook --execute --inplace exp1_mnist.ipynb
```

Rebuild the PDF:

```bash
python report/build_report.py --repo-url https://github.com/demon6424/csa3007-deep-learning-lab
```

All runs use seed 42 and deterministic TensorFlow ops, so results repeat exactly on the
same machine and library versions.
