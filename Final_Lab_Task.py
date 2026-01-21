# SENTIMENT ANALYSIS USING MACHINE LEARNING
# Human-written dummy dataset + complete ML workflow

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# 1️⃣ Human-like Dummy Dataset (Bigger Dataset)
data = {
    "text": [
        "I really loved this product, it works perfectly",
        "This was a complete waste of money",
        "The quality is amazing and delivery was fast",
        "I am not happy with this purchase",
        "Totally satisfied, will buy again",
        "Worst experience I have ever had",
        "The service was good and staff was friendly",
        "Very poor quality, broke after one use",
        "I am impressed with the performance",
        "Not worth the price at all",
        "Excellent product and great customer support",
        "I regret buying this item",
        "Everything works fine and as expected",
        "The product stopped working after a week",
        "Good value for money",
        "I will never recommend this to anyone",
        "Packaging was nice and product works well",
        "Terrible product, very disappointing",
        "Happy with my purchase overall",
        "Extremely bad quality and late delivery",
        "Satisfied with the results",
        "This item does not meet my expectations",
        "Product quality is decent for the price",
        "I am very disappointed with this product",
        "Nice experience, smooth usage",
        "Completely useless and poorly built",
        "The item arrived on time and works great",
        "Bad design and uncomfortable to use",
        "I like the build quality",
        "This was a bad decision to buy"
    ],

    "sentiment": [
        "Positive", "Negative", "Positive", "Negative", "Positive",
        "Negative", "Positive", "Negative", "Positive", "Negative",
        "Positive", "Negative", "Positive", "Negative", "Positive",
        "Negative", "Positive", "Negative", "Positive", "Negative",
        "Positive", "Negative", "Positive", "Negative", "Positive",
        "Negative", "Positive", "Negative", "Positive", "Negative"
    ]
}

df = pd.DataFrame(data)
print("Dataset Preview:\n")
print(df.head())

# 2️⃣ Feature Extraction (Text → Numeric)
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["sentiment"]

# 3️⃣ Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 4️⃣ Model Training
model = MultinomialNB()
model.fit(X_train, y_train)

# 5️⃣ Prediction
y_pred = model.predict(X_test)

# 6️⃣ Evaluation
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# 7️⃣ Custom Testing
test_sentences = [
    "I am happy with this product",
    "Very bad quality and not recommended"
]

test_vector = vectorizer.transform(test_sentences)
predictions = model.predict(test_vector)

print("\nCustom Predictions:")
for text, pred in zip(test_sentences, predictions):
    print(f"{text}  -->  {pred}")
