"""Scoring a URL with the trained model - pure Python, no scikit-learn needed.

The model is stored as JSON (models/urlguard.json), NOT as a pickle file.
Loading a pickle can run arbitrary code, so a tampered model file could take
over your computer; JSON is only data. JSON also keeps working across
library versions.

The maths reproduces what scikit-learn does at training time:
  1. character n-grams (2-5 letters) of the domain, TF-IDF weighted
     (sublinear term frequency x inverse document frequency, L2-normalised)
  2. a few numeric features, standardised (value - mean) / scale
  3. logistic regression: probability = sigmoid(intercept + sum(weight x feature))
"""

import json
import math
from collections import Counter
from pathlib import Path

from .features import NUMERIC_FEATURES, OFFICIAL_DOMAINS, domain_key, explain_numeric, numeric

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "urlguard.json"


def char_wb_ngrams(text, lo=2, hi=5):
    """Same as scikit-learn's analyzer='char_wb': n-grams inside each word, padded with spaces."""
    grams = []
    for word in text.lower().split():
        w = f" {word} "
        for n in range(lo, hi + 1):
            offset = 0
            grams.append(w[offset:offset + n])
            while offset + n < len(w):
                offset += 1
                grams.append(w[offset:offset + n])
            if offset == 0:   # word shorter than n: counted once
                break
    return grams


class Model:
    def __init__(self, data):
        self.vocab = data["vocab"]                 # ngram -> [idf, weight]
        self.numeric = data["numeric"]             # name  -> [mean, scale, weight]
        self.intercept = data["intercept"]
        self.ngram_range = tuple(data.get("ngram_range", (2, 5)))
        self.meta = data.get("meta", {})

    @classmethod
    def load(cls, path=DEFAULT_MODEL):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def _ngram_contributions(self, domain):
        counts = Counter(g for g in char_wb_ngrams(domain, *self.ngram_range) if g in self.vocab)
        values = {g: (1 + math.log(c)) * self.vocab[g][0] for g, c in counts.items()}   # sublinear tf x idf
        norm = math.sqrt(sum(v * v for v in values.values())) or 1.0
        return {g: (v / norm) * self.vocab[g][1] for g, v in values.items()}

    def _numeric_contributions(self, domain):
        feats = numeric(domain)
        return {name: ((feats[name] - mean) / (scale or 1.0)) * weight
                for name, (mean, scale, weight) in self.numeric.items() if name in NUMERIC_FEATURES}

    def score(self, url):
        domain = domain_key(url)
        grams = self._ngram_contributions(domain)
        nums = self._numeric_contributions(domain)
        z = self.intercept + sum(grams.values()) + sum(nums.values())
        prob = 1 / (1 + math.exp(-max(min(z, 50), -50)))
        official = domain in OFFICIAL_DOMAINS
        notes = explain_numeric(domain)
        if official:
            notes = [f"{domain} is a brand's official domain (allowlist), so the model's score is overridden"]
        return {"url": url, "domain": domain, "probability": prob,
                "verdict": "Low risk (official domain)" if official else verdict(prob), "allowlisted": official,
                "ngram_contributions": grams, "numeric_contributions": nums, "notes": notes}


def verdict(prob):
    if prob >= 0.8:
        return "Likely phishing"
    if prob >= 0.5:
        return "Suspicious"
    return "Low risk"


def top_signals(result, k=5):
    """The character patterns that pushed the score up (towards phishing) and down."""
    items = sorted(result["ngram_contributions"].items(), key=lambda kv: kv[1])
    up = [(g.strip() or "·", round(v, 3)) for g, v in reversed(items[-k:]) if v > 0]
    down = [(g.strip() or "·", round(v, 3)) for g, v in items[:k] if v < 0]
    return up, down
