"""
Feature Extractor - Spam Classifier
=====================================
Text preprocessing and feature extraction using NLP.
"""

import re
import string


# Spam indicator words
SPAM_WORDS = [
    "free", "winner", "won", "prize", "claim", "urgent", "act now",
    "limited time", "offer", "click here", "subscribe", "unsubscribe",
    "casino", "lottery", "guaranteed", "million", "billion", "cash",
    "credit", "debt", "loan", "investment", "earn", "income", "profit",
    "discount", "sale", "buy now", "order now", "cheap", "affordable",
    "congratulations", "selected", "chosen", "exclusive", "special",
    "password", "verify", "account", "suspended", "blocked", "confirm",
    "nigeria", "inheritance", "transfer", "bitcoin", "crypto", "forex",
    "viagra", "cialis", "pharmacy", "pills", "weight loss", "diet"
]


def preprocess_text(text):
    """
    Clean and preprocess text for ML model.
    - Lowercase
    - Remove punctuation
    - Remove extra spaces
    - Keep important spam signals
    """
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', ' url ', text)  # replace URLs
    text = re.sub(r'\b\d+\b', ' num ', text)          # replace numbers
    text = re.sub(r'[^\w\s]', ' ', text)              # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()           # clean spaces
    return text


def extract_features(text):
    """
    Extract hand-crafted features from email text.
    Returns a dictionary of feature_name -> value.
    """
    features = {}
    text_lower = text.lower()
    words = text_lower.split()

    # 1. Total length
    features["text_length"] = len(text)

    # 2. Word count
    features["word_count"] = len(words)

    # 3. Uppercase ratio (spammers use CAPS A LOT)
    upper_chars = sum(1 for c in text if c.isupper())
    features["uppercase_ratio"] = round(upper_chars / len(text), 4) if text else 0

    # 4. Exclamation marks (spam loves !!!)
    features["exclamation_count"] = text.count("!")

    # 5. Question marks
    features["question_count"] = text.count("?")

    # 6. Dollar signs ($$$)
    features["dollar_count"] = text.count("$")

    # 7. Contains URL
    features["has_url"] = 1 if re.search(r'http|www|\.com|\.net', text_lower) else 0

    # 8. Contains phone number
    features["has_phone"] = 1 if re.search(r'\d{10}|\d{3}[-.\s]\d{3}', text) else 0

    # 9. Spam word count
    spam_word_hits = sum(1 for word in SPAM_WORDS if word in text_lower)
    features["spam_word_count"] = spam_word_hits

    # 10. Has spam words
    features["has_spam_words"] = 1 if spam_word_hits > 0 else 0

    # 11. Number ratio
    digits = sum(c.isdigit() for c in text)
    features["digit_ratio"] = round(digits / len(text), 4) if text else 0

    # 12. Average word length
    if words:
        features["avg_word_length"] = round(sum(len(w) for w in words) / len(words), 4)
    else:
        features["avg_word_length"] = 0

    # 13. Contains "free"
    features["has_free"] = 1 if "free" in text_lower else 0

    # 14. Contains "click"
    features["has_click"] = 1 if "click" in text_lower else 0

    # 15. Contains "win" or "winner"
    features["has_win"] = 1 if re.search(r'\bwin\b|\bwinner\b|\bwon\b', text_lower) else 0

    return features
