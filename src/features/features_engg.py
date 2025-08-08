import numpy as np
import pandas as pd

import re
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer
import os

train_data = pd.read_csv("data/processed/train.csv").dropna(subset=['content'])
test_data = pd.read_csv("data/processed/test.csv").dropna(subset=['content'])

x_train = train_data['content'].values
y_train = train_data['sentiment'].values

x_test = test_data['content'].values
y_test = test_data['sentiment'].values

# Apply Bag of Words (CountVectorizer)
vectorizer = CountVectorizer()

# Fit the vectorizer on the training data and transform it
x_train_bow = vectorizer.fit_transform(x_train)

# Transform the test data using the same vectorizer
x_test_bow = vectorizer.transform(x_test)

train_df = pd.DataFrame(x_train_bow.toarray())

train_df['sentiment'] = y_train

test_df = pd.DataFrame(x_test_bow.toarray())
test_df['sentiment'] = y_test

train_df.to_csv("data/interim/train_bow.csv", index=False)
test_df.to_csv("data/interim/test_bow.csv", index=False)



