"""
Spam Email Classifier
=====================
Classifies emails/messages as SPAM or HAM (legitimate)
using Natural Language Processing and Machine Learning.

Usage:
    python classifier.py
    python classifier.py --text "You won a free prize! Click here!"
    python classifier.py --batch sample_emails.txt
"""

import os
import sys
import pickle
import argparse

from feature_extractor import extract_features, preprocess_text

RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"


def load_model(path="models/spam_classifier.pkl"):
    if not os.path.exists(path):
        print(RED + "Model not found! Run: python train_model.py first" + RESET)
        sys.exit(1)
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["model"], data["vectorizer"], data.get("model_name", "Unknown")


def predict(text, model, vectorizer):
    cleaned = preprocess_text(text)
    X = vectorizer.transform([cleaned])
    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0]

    spam_prob = round(probability[1] * 100, 2)
    ham_prob  = round(probability[0] * 100, 2)

    if spam_prob >= 75:
        risk = "HIGH"
    elif spam_prob >= 45:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "text": text,
        "prediction": "SPAM" if prediction == 1 else "HAM (Legitimate)",
        "spam_probability": spam_prob,
        "ham_probability": ham_prob,
        "risk": risk,
        "cleaned_text": cleaned
    }


def display_result(result, verbose=False):
    pred      = result["prediction"]
    spam_prob = result["spam_probability"]
    ham_prob  = result["ham_probability"]
    risk      = result["risk"]
    text      = result["text"]

    color  = RED if "SPAM" in pred else GREEN
    icon   = "🚨 SPAM" if "SPAM" in pred else "✅ LEGIT"
    risk_c = RED if risk == "HIGH" else (YELLOW if risk == "MEDIUM" else GREEN)

    print("\n" + "-" * 60)
    print("  Message : " + text[:65] + ("..." if len(text) > 65 else ""))
    print("  Result  : " + color + BOLD + pred + RESET)
    print("  Score   : Spam " + RED + str(spam_prob) + "%" + RESET +
          "  |  Legit " + GREEN + str(ham_prob) + "%" + RESET)
    print("  Risk    : " + risk_c + BOLD + risk + RESET)
    print("-" * 60)


def interactive_mode(model, vectorizer, model_name):
    print("\n" + "=" * 60)
    print("  SPAM EMAIL CLASSIFIER")
    print("  Model: " + model_name)
    print("=" * 60)
    print("  Type any email/message to check if it's spam.")
    print("  Type 'quit' to exit.")
    print("=" * 60)

    while True:
        try:
            text = input("\nEnter message: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break
        if not text:
            continue
        if text.lower() in ("quit", "exit", "q"):
            print("\nGoodbye!\n")
            break
        result = predict(text, model, vectorizer)
        display_result(result, verbose=True)


def batch_file(model, vectorizer, filepath):
    if not os.path.exists(filepath):
        print("File not found: " + filepath)
        return
    with open(filepath, encoding="utf-8") as f:
        messages = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    print("\nScanning " + str(len(messages)) + " messages...\n")
    results = []
    for msg in messages:
        result = predict(msg, model, vectorizer)
        results.append(result)
        display_result(result)
    spam_count = sum(1 for r in results if "SPAM" in r["prediction"])
    print("\nSummary: " + RED + str(spam_count) + " spam" + RESET +
          " | " + GREEN + str(len(results) - spam_count) + " legitimate" + RESET +
          " out of " + str(len(results)) + " messages\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Spam Email Classifier")
    parser.add_argument("--text",  type=str, help="Single message to classify")
    parser.add_argument("--batch", type=str, help="Path to text file with messages")
    args = parser.parse_args()

    model, vectorizer, model_name = load_model()

    if args.text:
        result = predict(args.text, model, vectorizer)
        display_result(result, verbose=True)
    elif args.batch:
        batch_file(model, vectorizer, args.batch)
    else:
        interactive_mode(model, vectorizer, model_name)
