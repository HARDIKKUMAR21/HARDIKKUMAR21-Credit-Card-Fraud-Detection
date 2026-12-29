# Credit Card Fraud Detection

A Python machine learning project exploring credit card fraud detection using a Random Forest classifier. The main focus is understanding class imbalance, performing exploratory data analysis (EDA), and evaluating a baseline classification model.

## Dataset

The project uses the [Credit Card Fraud Detection dataset on Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud).

| Class | Transactions |
| --- | ---: |
| Legitimate (0) | 284,315 |
| Fraudulent (1) | 492 |
| Total | 284,807 |

Fraudulent transactions account for approximately 0.173% of the dataset. This class imbalance is the main challenge explored in the project.

The CSV is not included in this repository. Download `creditcard.csv` from the dataset link above.

## Approach

1. Load the dataset using Pandas and inspect its structure and class distribution.
2. Generate an exploratory data analysis report using YData Profiling.
3. Randomly sample 492 legitimate transactions and combine them with the 492 fraudulent transactions.
4. Split the balanced dataset into training and testing sets (50:50).
5. Train a Random Forest classifier using scikit-learn.
6. Print accuracy, a confusion matrix, and a classification report containing precision, recall and F1-score.
7. Save and reload the trained model using Pickle.

## Exploratory data analysis

The [EDA Report](EDA%20Report.pdf) contains the descriptive statistics, variable distributions, correlations and missing-value analysis. It identifies 31 variables, no missing cells and 773 duplicate rows. The current training script does not remove these duplicates.

## Project files

| File | Purpose |
| --- | --- |
| `Main.py` | Data loading, EDA, under-sampling, model training, evaluation and model serialization |
| `EDA Report.pdf` | Exploratory data analysis report |

## How to run

### Run locally

Clone the repository:

```bash
git clone https://github.com/HARDIKKUMAR21/HARDIKKUMAR21-Credit-Card-Fraud-Detection.git
cd HARDIKKUMAR21-Credit-Card-Fraud-Detection
```

Create and activate a Python virtual environment, then install the dependencies (macOS/Linux):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pandas numpy scikit-learn ydata-profiling
```

Download `creditcard.csv` from Kaggle, create a `data` directory and place the CSV inside it.

`Main.py` currently uses a Google Colab/Google Drive dataset path. Before running locally, change the `pd.read_csv(...)` line to:

```python
df = pd.read_csv("data/creditcard.csv")
```

Run the script:

```bash
python Main.py
```

The script generates `EDA2.html`, prints the model evaluation metrics and saves the trained classifier as `model.pkl`.

### Run in Google Colab

Alternatively, mount Google Drive and place the dataset in the location used by `pd.read_csv` in `Main.py`, or update the path to your uploaded CSV. Install any missing dependencies using `%pip install pandas numpy scikit-learn ydata-profiling` before executing the code.

## Results and limitations

This is an exploratory baseline rather than a production fraud detection system. The current workflow balances the dataset before splitting it, so the test set is also artificially balanced and its metrics do not measure performance at the original fraud rate. The printed results should therefore be interpreted only as performance on the sampled dataset.

Random Forest uses its default hyperparameters in this project. The sampling and model training do not have fixed random seeds, and metrics may vary across runs. No independently verified numeric performance scores are published here.

A future improvement would be to split the original dataset first, apply under-sampling only to the training set, address duplicate records, and evaluate on the untouched test set using precision, recall, F1-score and precision-recall AUC.

## Technologies

Python, Pandas, NumPy, scikit-learn, YData Profiling, Google Colab and Pickle.
