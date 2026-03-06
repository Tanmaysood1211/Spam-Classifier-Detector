"""
Model Training Script - Spam Email Classifier
==============================================
Trains a Naive Bayes + Random Forest classifier.

Usage:
    python train_model.py
"""

import os
import pickle
import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

from feature_extractor import preprocess_text


# ─────────────────────────────────────────────
# SAMPLE DATASET
# For better accuracy, use the real SMS Spam dataset:
# https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
# ─────────────────────────────────────────────

SPAM_MESSAGES = [
    "Congratulations! You've won a FREE iPhone! Click here to claim your prize now!",
    "URGENT: Your account has been suspended. Verify your details immediately at www.fake-bank.com",
    "You have been selected for a $1,000,000 lottery! Send your bank details to claim.",
    "FREE MONEY! Earn $5000 per week working from home. No experience needed!",
    "WINNER!! As a valued customer you have been selected to receive a 900 prize reward!",
    "Call now! Limited time offer. Buy 2 get 3 free on all products. Call 09061743386",
    "Claim your FREE gift now! Text YES to 88888. T&Cs apply.",
    "You won $500 Walmart gift card. Click to claim: www.scam-link.com",
    "CHEAP VIAGRA! Get 80% discount. Order now at www.fake-pharmacy.com",
    "Your PayPal account is blocked! Login immediately: www.paypal-fake.com/verify",
    "Hot singles in your area want to meet you! Click here FREE!",
    "Congratulations! Your email has won 2 million dollars in our annual draw!",
    "Make $3000 a day from home! Guaranteed income. Click here to start!",
    "FINAL NOTICE: You owe $500. Pay now to avoid legal action. Call 1800-SCAM",
    "Free entry in 2 a weekly comp to win FA Cup final tkts 21st May 2005.",
    "Nigeria prince needs your help transferring $10 million. You keep 30%!",
    "Buy cheap meds online! No prescription needed. 90% off all drugs!",
    "You are a winner of the UK national lottery! Claim your prize now!",
    "Earn bitcoin fast! Guaranteed 300% returns. Invest now at crypto-scam.com",
    "Your package is on hold. Pay $2 customs fee: www.fake-delivery.com",
    "LIMITED OFFER: Get rich quick! Work from home earn thousands daily!!!",
    "FREE casino chips! Sign up now and get $500 bonus. www.casino-scam.com",
    "ALERT: Suspicious login detected. Verify now: www.google-fake.com/login",
    "You have unclaimed rewards! Click here to get your $200 Amazon gift card!",
    "Lose 30 pounds in 30 days! Miracle weight loss pill. Order now FREE trial!",
]

HAM_MESSAGES = [
    "Hey, are you free to meet up for lunch tomorrow?",
    "Can you please send me the report by end of day?",
    "Happy birthday! Hope you have a wonderful day.",
    "The meeting has been rescheduled to 3pm on Friday.",
    "I will be late to the office today, traffic is bad.",
    "Thanks for your help with the project yesterday.",
    "Did you see the match last night? It was amazing!",
    "Please find attached the documents you requested.",
    "Can we reschedule our call to next week?",
    "Your order has been dispatched and will arrive tomorrow.",
    "Hi, I wanted to check in on how you are doing.",
    "The project deadline has been extended to next month.",
    "I have reviewed your code and left some comments.",
    "Let me know if you need any help with the assignment.",
    "We are having a team lunch on Thursday, want to join?",
    "Your subscription renewal is due on the 15th of this month.",
    "I enjoyed reading your article, very insightful!",
    "The conference call is at 10am, please join on time.",
    "Can you recommend a good restaurant near the office?",
    "I will send you the updated version of the document shortly.",
    "Great work on the presentation today, very professional.",
    "Your appointment is confirmed for Monday at 2pm.",
    "The library book you requested is now available.",
    "Just checking if you received my previous email?",
    "I am working on the bug fix and will push the update soon.",
]


def build_dataset():
    print("Building dataset...")
    texts, labels = [], []
    for msg in SPAM_MESSAGES:
        texts.append(preprocess_text(msg))
        labels.append(1)  # 1 = Spam
    for msg in HAM_MESSAGES:
        texts.append(preprocess_text(msg))
        labels.append(0)  # 0 = Ham
    print("Dataset: " + str(len(labels)) + " messages (" +
          str(sum(labels)) + " spam, " + str(len(labels)-sum(labels)) + " ham)")
    return texts, labels


def train_and_evaluate(texts, labels):
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # TF-IDF Vectorizer — turns text into numbers
    vectorizer = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),  # unigrams and bigrams
        stop_words="english"
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)

    models = {
        "Naive Bayes":         MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    }

    best_model, best_acc, best_name = None, 0, ""

    print("\nTraining Models...\n" + "=" * 50)
    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        y_pred = model.predict(X_test_vec)
        acc = accuracy_score(y_test, y_pred)
        print("Model    : " + name)
        print("Accuracy : " + str(round(acc * 100, 2)) + "%")
        print("-" * 50)
        if acc > best_acc:
            best_acc, best_model, best_name = acc, model, name

    print("\nBest Model: " + best_name + " (" + str(round(best_acc * 100, 2)) + "%)\n")
    y_pred_best = best_model.predict(X_test_vec)
    print(classification_report(y_test, y_pred_best, target_names=["Ham", "Spam"]))

    return best_model, vectorizer, best_name


def save_model(model, vectorizer, model_name):
    os.makedirs("models", exist_ok=True)
    path = "models/spam_classifier.pkl"
    with open(path, "wb") as f:
        pickle.dump({
            "model": model,
            "vectorizer": vectorizer,
            "model_name": model_name
        }, f)
    print("Model saved to: " + path)


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  SPAM EMAIL CLASSIFIER - MODEL TRAINING")
    print("=" * 50 + "\n")
    texts, labels = build_dataset()
    best_model, vectorizer, best_name = train_and_evaluate(texts, labels)
    save_model(best_model, vectorizer, best_name)
    print("\nDone! Now run: python classifier.py")
    print("=" * 50 + "\n")
