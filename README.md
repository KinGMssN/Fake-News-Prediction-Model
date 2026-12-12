<div align="center">

---

## 📖 Overview

Fake and genuine articles tend to use language differently. This project turns that difference into numbers: it cleans each article, converts the words into **TF-IDF** weights, and trains a **Logistic Regression** model on them.

> ⚠️ The model learns word patterns, not facts. It cannot check whether a claim is true, so treat it as a learning project, not a fact-checker.

## 🗂️ Dataset

**WELFake**: a collection of news articles merged from four sources.

| Property       | Value                                                      |
| -------------- | ---------------------------------------------------------- |
| Articles       | 72,134 (37,106 fake, 35,028 real)                          |
| Sources merged | Kaggle, McIntire, Reuters, BuzzFeed Political              |
| Columns        | serial number, `title`, `text`, `label`              |
| Missing values | `title`: 558, `text`: 39 (filled with an empty string) |

**Source:** [WELFake dataset on Zenodo](https://doi.org/10.5281/zenodo.4561253), also on [Kaggle](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification). The CSV holds 78,098 entries, of which 72,134 are used.

Original study: Verma, P. K., Agrawal, P., Amorim, I., & Prodan, R. (2021). "WELFake: Word Embedding Over Linguistic Features for Fake News Detection", *IEEE Transactions on Computational Social Systems*. https://doi.org/10.1109/TCSS.2021.3068519

> 🏷️ **Label note:** the dataset page documents `label` as **0 = fake, 1 = real**. The notebook's final cell reads it the other way (`0` = Real, `1` = Fake), and its sample rows look consistent with that reading. Check the label meaning against your copy of the CSV before relying on the printed verdict, and flip the message in the last cell if needed.

### 🔍 At a glance

<p align="center">
  <img src="assets/dataset_insights.svg" alt="Animated class balance, missing values and key dataset counts" width="100%"/>
</p>

- **Balanced classes:** 51.4% fake and 48.6% real, so accuracy is a fair first metric here.
- **Very sparse features:** after vectorizing, each article uses about 189 of 162,203 terms, so 99.9% of the matrix is zeros. Sparse storage keeps it manageable.

## 🔄 Pipeline

<p align="center">
  <img src="assets/pipeline.svg" alt="Animated pipeline from loading data to evaluating accuracy" width="100%"/>
</p>

1. **Load** `WELFake_Dataset.csv` with pandas.
2. **Clean:** replace missing values with an empty string and merge `title` and `text` into one `content` column.
3. **Preprocess** every article (details below).
4. **Vectorize** with `TfidfVectorizer`, giving a 72,134 x 162,203 sparse matrix.
5. **Split** 80% train and 20% test, stratified by label (`random_state=2`): 57,707 and 14,427 articles.
6. **Train** `LogisticRegression()` and **evaluate** with `accuracy_score`.

### 🧹 Text preprocessing

<p align="center">
  <img src="assets/preprocess.svg" alt="Animated example of lowercasing, stopword removal and stemming" width="100%"/>
</p>

The `stemming()` function keeps letters only, lowercases, drops NLTK English stopwords, and reduces each word to its root with the Porter stemmer. A `lru_cache` on the stemmer speeds it up, and `tqdm` shows a progress bar.

## 📈 Results

<p align="center">
  <img src="assets/metrics.svg" alt="Animated accuracy bars and a 100-dot grid of correct and wrong predictions" width="100%"/>
</p>

| Set      | Articles |     Accuracy     |
| -------- | :------: | :--------------: |
| Training |  57,707  | **96.26%** |
| Test     |  14,427  | **94.78%** |

The test score is only about 1.5 points below training, so the model generalizes well. Accuracy is the only metric in the notebook; precision, recall and a confusion matrix would show which kind of mistake it makes more often.

## 🔮 Try the predictive system

```python
X_new = X_test[0]                    # one vectorized article
prediction = model.predict(X_new)

if prediction[0] == 0:
    print('The news is Real')
else:
    print('The news is Fake')
```

Example output from the notebook, where the true label is also `1`:

```
[1]
The news is Fake
```

## 🚀 Getting started

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install numpy pandas nltk scikit-learn tqdm jupyter
python -c "import nltk; nltk.download('stopwords')"
jupyter notebook Fake_News_Prediction.ipynb
```

1. Download `WELFake_Dataset.csv` from [Zenodo](https://doi.org/10.5281/zenodo.4561253) (about 245 MB) and place it in the project folder.
2. The notebook reads from `/content/WELFake_Dataset.csv`, which is the Google Colab path. If you run locally, change it:
   ```python
   news_dataset = pd.read_csv('WELFake_Dataset.csv')
   ```

Preprocessing all 72,134 articles takes a few minutes, which is what the progress bar is for.

## 📁 Project structure

```
.
├── Fake_News_Prediction.ipynb   # full workflow
├── WELFake_Dataset.csv          # dataset (download from Zenodo, see above)
├── assets/
│   ├── hero.svg                 # animated banner
│   ├── pipeline.svg             # animated pipeline
│   ├── preprocess.svg           # animated preprocessing demo
│   ├── dataset_insights.svg     # animated dataset facts
│   └── metrics.svg              # animated results
└── README.md
```

## 🛠️ Ideas for improvement

- Add a confusion matrix, precision, recall and F1.
- Fit `TfidfVectorizer` on the training set only (or use a `Pipeline`), so no test-set vocabulary leaks into training.
- Try bigrams, `min_df` and `max_features` to shrink the 162,203-term vocabulary.
- Keep negation words such as "not" and "no", which the NLTK stopword list removes.
- Compare with Naive Bayes, a linear SVM and a Passive Aggressive classifier, or try transformer models.
- Test on articles from a source outside the four merged ones, since a model can pick up a source's writing style instead of truthfulness.

## 🙏 Acknowledgements

Dataset by Pawan Kumar Verma, Prateek Agrawal, Ivone Amorim and Radu Prodan, shared on Zenodo and Kaggle.

<div align="center">
