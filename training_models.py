# IMPORT LIBRARIES

from datasets import load_dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
## Load Dataset
## This loads the EnterpriseRAG-Bench Dataset from HuggingFace site

print("Loading EnterpriseRAG-Bench...")

ds = load_dataset(
    "onyx-dot-app/EnterpriseRAG-Bench",
    "documents"
)

df = ds["test"].to_pandas()


# Downloads NLTK resources for preprocessing

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Loads Dataset from HuggingFace Site

ds = load_dataset(
    "onyx-dot-app/EnterpriseRAG-Bench",
    "documents"
)

df = ds["test"].to_pandas()

print("Dataset Loaded Successfully")

# !!IMPORTANT!! : Since I ran this prior i found out that loading 500k records takes almost an hour and heats up my laptop. 
# instead i will be using only 10% of the entire dataset. Which should be big enough for analysis

df = df.sample(
    n=50000,
    random_state=42
)

# Data Inspection to ensure that there is no missing values and proper values are accounted for

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nSource Type Distribution:")
print(df["source_type"].value_counts())

# Bar Chart of different sources found in this dataset

counts = df["source_type"].value_counts()

plt.figure(figsize=(10,5))

counts.plot(kind="bar")

plt.title("Enterprise Document Source Distribution")

plt.ylabel("Document Count")

plt.tight_layout()

plt.savefig(
    "source_distribution.png",
    dpi=300
)

plt.show()

# Cleans up any missing value from initial data inspection

df["title"] = df["title"].fillna("")
df["content"] = df["content"].fillna("")

# !!IMPORTANT!!: Combining both Title and Content into a single text field to better ensure what the model will read

df["text"] = (
    df["title"] +
    " " +
    df["content"]
)

# NLP preprocessing step

stop_words = set(
    stopwords.words("english")
)

lemmatizer = WordNetLemmatizer()

# Part of Data preprocessing, This is Text cleaning, Tokenization, and Vectorization

def preprocess_text(text):

    # lowercase conversion
    text = text.lower()

    # remove numbers
    text = re.sub(
        r'\d+',
        '',
        text
    )

    # remove punctuation/special characters
    text = re.sub(
        r'[^\w\s]',
        '',
        text
    )

    # tokenize words
    tokens = word_tokenize(text)

    # remove stopwords
    tokens = [
        word
        for word in tokens
        if word not in stop_words
    ]

    # lemmatization
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

    return " ".join(tokens)

# Applies all NLP preprocessing steps above

print("\nPreprocessing Text Data...")

df["clean_text"] = (
    df["text"]
    .astype(str)
    .apply(preprocess_text)
)

print("Text Preprocessing Complete")

# Defines features and targets

X = df["clean_text"]

y = df["source_type"]

# Split Training/Test Data. This time using random state 42 since it is the general rule of thumb based on feedback

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# TF-IDF vectorization, this converts text into numerical feature vectors by weighting each term using its Term Frequency (TF) and Inverse Document Frequency (IDF).

vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1,2)
)

X_train_tfidf = vectorizer.fit_transform(
    X_train
)

X_test_tfidf = vectorizer.transform(
    X_test
)

print("\nTF-IDF Matrix Created")

# These are the models i will be testing against to ensure results are extracted. Naive Baynes, Logistic regression, and Linear SVM

models = {

    "Naive Bayes":
        MultinomialNB(),

    "Logistic Regression":
        LogisticRegression(
            max_iter=1000
        ),

    "Linear SVM":
        LinearSVC()

}

# Training and evaluating the earlier models

results = []

for model_name, model in models.items():

    print("\n" + "="*60)
    print(f"Training {model_name}")

    model.fit(
        X_train_tfidf,
        y_train
    )

    predictions = model.predict(
        X_test_tfidf
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="weighted"
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted"
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted"
    )

    print(
        f"Accuracy: {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall: {recall:.4f}"
    )

    print(
        f"F1 Score: {f1:.4f}"
    )

    results.append([
        model_name,
        accuracy,
        precision,
        recall,
        f1
    ])

# Comparison table of results of each's model accuracy, precision, etc...

results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]
)

print("\nModel Comparison:")
print(results_df)

# This saves the result into a CV to display on GitHub

results_df.to_csv(
    "model_results.csv",
    index=False
)

print(
    "\nResults exported to model_results.csv"
)