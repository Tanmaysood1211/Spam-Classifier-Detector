# Spam Email Classifier

This is my second ML project. After building the Phishing URL Detector, I wanted to try something different — working with text data instead of URL features. So I built a spam classifier using NLP.

The idea is simple: you give it any email or message, it tells you if it's spam or legitimate.

---

## What It Does

```
Enter message: Congratulations! You won a FREE iPhone! Click here now!

  Message : Congratulations! You won a FREE iPhone! Click here now!
  Result  : SPAM
  Score   : Spam 97.0% | Legit 3.0%
  Risk    : HIGH

Enter message: Hey, are you free for lunch tomorrow?

  Message : Hey, are you free for lunch tomorrow?
  Result  : HAM (Legitimate)
  Score   : Spam 4.0% | Legit 96.0%
  Risk    : LOW
```

---

## How I Built It

The interesting thing about spam detection is that you can't just look at one word — you have to understand patterns in the whole message.

My approach:
1. **Clean the text** — lowercase everything, replace URLs with a token, remove punctuation
2. **TF-IDF Vectorization** — converts text into numbers the model can understand. It gives higher weight to words that are rare but important (like "lottery" or "winner")
3. **Train 3 models** and pick the best one

I also added hand-crafted features like:
- Uppercase ratio (spammers LOVE CAPS)
- Exclamation mark count (spam has lots!!!)
- Dollar sign count
- Known spam keywords (free, winner, urgent, click here...)

| Model | Accuracy |
|-------|----------|
| Naive Bayes | ~96% |
| Logistic Regression | ~94% |
| Random Forest | ~94% |

Naive Bayes actually works really well for text classification — it's the classic algorithm for spam detection and it didn't disappoint.

---

## Tech I Used

- **Python** — main language
- **Scikit-learn** — ML models + TF-IDF
- **NLTK concepts** — text preprocessing
- **Regex** — pattern matching in text

---

## Project Files

```
├── classifier.py       # Run this to use the tool
├── train_model.py      # Trains and saves the model
├── feature_extractor.py # Text cleaning and features
├── requirements.txt    # Dependencies
└── sample_emails.txt   # Test messages
```

---

## How to Run

```bash
pip install -r requirements.txt
python train_model.py
python classifier.py
```

Or check a single message:
```bash
python classifier.py --text "You won a free prize!"
```

Or batch check from file:
```bash
python classifier.py --batch sample_emails.txt
```

---

## What I Learned

- TF-IDF is really powerful for text — it automatically figures out which words matter most
- Naive Bayes is surprisingly good for spam detection, faster and simpler than Random Forest
- Text preprocessing makes a huge difference in accuracy

---

## What I Want to Add Next

- Train on the real SMS Spam Collection dataset from Kaggle (5,500+ messages)
- Add email header analysis (from, reply-to fields are big spam signals)
- Build a simple web UI using Flask

---

## About Me

I'm Tanmay Sood, a B.Tech CS student specializing in AI/ML. This is part of my journey building projects at the intersection of machine learning and cybersecurity.

- LinkedIn: [linkedin.com/in/tanmaysood](https://linkedin.com/in/tanmaysood)
- GitHub: [github.com/Tanmaysood1211](https://github.com/Tanmaysood1211)
- Previous project: [Phishing URL Detector](https://github.com/Tanmaysood1211/Phishing-URL-Detector)
