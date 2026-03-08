# 🧠 Duplicate Question Detection (Quora Dataset)

Detect whether two questions are duplicates using **Natural Language Processing (NLP)** and **Deep Learning** techniques.

This project compares three different approaches:

* Logistic Regression (TF-IDF + Cosine Similarity)
* Siamese LSTM
* TinyBERT Transformer

The goal is to determine which model performs best for **semantic question similarity detection**.

---

# 📂 Dataset

This project uses the **Quora Question Pairs dataset** from the Kaggle competition.

Dataset Source
https://www.kaggle.com/competitions/quora-question-pairs

The dataset contains **pairs of questions** along with a label indicating whether they are duplicates.

### Dataset Structure

| Column       | Description                 |
| ------------ | --------------------------- |
| id           | Unique identifier           |
| qid1         | Question 1 ID               |
| qid2         | Question 2 ID               |
| question1    | First question              |
| question2    | Second question             |
| is_duplicate | 1 if duplicate, 0 otherwise |

Dataset Size:

* **404,290 question pairs**

---

# 🎯 Project Objective

Duplicate question detection is an important NLP task used in platforms like:

* Quora
* Stack Overflow
* Customer support systems
* Search engines

The objective is to automatically determine whether two questions **have the same meaning**, even if they are written differently.

Example:

Q1: How can I learn Python quickly?
Q2: What is the fastest way to master Python?

These questions are **semantically identical**, even though the wording is different.

---

# ⚙️ Technologies Used

### Programming Language

* Python

### Libraries

* pandas
* numpy
* matplotlib
* seaborn
* scikit-learn
* nltk
* wordcloud
* tensorflow / keras
* pytorch
* transformers

### Models Implemented

* Logistic Regression
* Siamese LSTM
* TinyBERT Transformer

---

# 📁 Project Structure

```
quora-duplicate-question-detection
│
├── notebooks
│   └── duplicate_question_detection.ipynb
│
├── images
│   ├── class_distribution.png
│   ├── question_length_distribution.png
│   ├── wordcloud_duplicate_questions.png
│   └── model_comparison.png
│
├── requirements.txt
│
├── .gitignore
│
└── README.md
```

---

# 📥 Download Dataset

The dataset is **not included in this repository** because of GitHub file size limits.

Download it from Kaggle:

https://www.kaggle.com/competitions/quora-question-pairs

After downloading, place the files in a folder named:

```
data/
```

Example:

```
data/
 ├── train.csv
 └── test.csv
```

---

# 🔎 Exploratory Data Analysis

## Class Distribution

The dataset contains both duplicate and non-duplicate question pairs.

Most pairs are **non-duplicate**, making the dataset slightly imbalanced.

### Visualization

![Class Distribution](images/class_distribution.png)

---

## Question Length Distribution

We analyzed the length of questions to understand typical text size.

Observations:

* Most questions contain **20–120 characters**
* Distribution is slightly **right-skewed**

### Visualization

![Question Length Distribution](images/question_length_distribution.png)

---

## WordCloud Analysis

A word cloud was generated to visualize common words appearing in duplicate questions.

Frequent words include:

* people
* best
* way
* life
* make
* difference
* india

### Visualization

![WordCloud Duplicate Questions](images/wordcloud_duplicate_questions.png)

---

# 🧹 Text Preprocessing

The following preprocessing steps were applied:

1. Convert text to lowercase
2. Remove punctuation and numbers
3. Tokenize sentences
4. Remove stopwords
5. Apply lemmatization

Example:

Original:

```
What is the step by step guide to invest in share market in India?
```

Processed:

```
step step guide invest share market india
```

---

# 🧮 Feature Engineering

### TF-IDF Vectorization

Text is converted into numerical vectors using **TF-IDF**.

### Cosine Similarity

Cosine similarity measures the similarity between two questions:

```
Similarity = (A · B) / (||A|| × ||B||)
```

Values range between:

* **1 → identical**
* **0 → completely different**

---

# 🤖 Models Implemented

## 1️⃣ Logistic Regression (Baseline)

Features used:

* TF-IDF vectors
* Cosine similarity

This serves as a **baseline machine learning model**.

---

## 2️⃣ Siamese LSTM

Architecture:

```
Question 1 → Embedding → LSTM
                                → Concatenate → Dense → Prediction
Question 2 → Embedding → LSTM
```

Advantages:

* Captures **word order**
* Learns **semantic representations**
* Works well for **sentence similarity tasks**

---

## 3️⃣ TinyBERT Transformer

TinyBERT is a **lightweight transformer model** derived from BERT.

Advantages:

* Contextual embeddings
* Bidirectional language understanding
* Strong semantic similarity detection

Model used:

```
huawei-noah/TinyBERT_General_4L_312D
```

---

# 📊 Model Evaluation

Models were evaluated using:

* Accuracy
* Precision
* Recall
* F1-Score

### Logistic Regression

Accuracy: 0.647
F1 Score: 0.454

---

### Siamese LSTM

Accuracy: 0.802
F1 Score: 0.710

---

### TinyBERT Transformer

Accuracy: 0.898
F1 Score: 0.870

---

# 📈 Model Comparison

| Model                | Accuracy  | Precision | Recall    | F1 Score  |
| -------------------- | --------- | --------- | --------- | --------- |
| Logistic Regression  | 0.647     | 0.534     | 0.395     | 0.454     |
| Siamese LSTM         | 0.802     | 0.774     | 0.657     | 0.711     |
| TinyBERT Transformer | **0.898** | **0.820** | **0.926** | **0.870** |

### Visualization

![Model Comparison](images/model_comparison.png)

---

# 🏆 Best Model

The **TinyBERT Transformer** achieved the best performance.

Final Scores:

Accuracy: 0.8977
Precision: 0.8203
Recall: 0.9258
F1 Score: 0.8699

TinyBERT performs best because it captures **deep contextual relationships between sentences**.

---

# 🚀 How to Run the Project

### 1️⃣ Install Dependencies

```
pip install -r requirements.txt
```

### 2️⃣ Run the Notebook

Open the notebook:

```
notebooks/duplicate_question_detection.ipynb
```

Run all cells to reproduce the results.

---

# 📌 Applications

Duplicate question detection can be used in:

* Question-answering platforms
* Chatbots
* Search engines
* Customer support automation
* Knowledge base deduplication

---

# 📚 References

Dataset:

Quora Question Pairs
https://www.kaggle.com/competitions/quora-question-pairs

TinyBERT Paper:

https://arxiv.org/abs/1909.10351

---

# 👨‍💻 Author

### Muhammed Shihab P

Machine Learning Engineer focused on:

* `NLP Systems`
* `Deep Learning`
* `Transformers`
* `Production ML pipelines`
