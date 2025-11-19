import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer

true_news = pd.read_csv('True.csv')
fake_news = pd.read_csv('Fake.csv')
true_news['label'] = 1
fake_news['label'] = 0
data = pd.concat([true_news, fake_news])
X = data['text']
y = data['label']

vectorizer = TfidfVectorizer(stop_words='english', max_df=0.75)
X_vec = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, stratify=y, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)
