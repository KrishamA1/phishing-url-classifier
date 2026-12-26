# URLGuard: Phishing URL Classifier

**A machine-learning model that estimates whether a web address is a phishing link, using only the address itself (it never visits the site), and explains its reasoning. It also shows how a model can score 99.7% and still be useless, and how to build an honest one instead.**

[![tests](https://github.com/KrishamA1/phishing-url-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/KrishamA1/phishing-url-classifier/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-training-F7931E?logo=scikitlearn&logoColor=white) ![Dataset](https://img.shields.io/badge/data-PhiUSIIL%20235k%20URLs-0e5e54) ![Model](https://img.shields.io/badge/model-JSON%2C%20no%20pickle-2e7d32)

```
hxxp://paypal-secure-login[.]firebaseapp[.]com/verify
  Domain judged : paypal-secure-login.firebaseapp.com
  Verdict       : Likely phishing  (phishing probability 100%)
  • contains a well-known brand name: paypal
  • contains words often used in phishing: login, secure
  • is on a free hosting or website-builder platform that phishing kits often abuse
  Patterns that raised the score: 'pay', 'cure', 'ecure', 'ogin'
```

---

## Contents
1. [What is this?](#what-is-this)
2. [Results at a glance](#results-at-a-glance)
3. [The shortcut problem (the most important part)](#the-shortcut-problem-the-most-important-part)
4. [Getting started (step by step)](#getting-started-step-by-step)
5. [How to use it](#how-to-use-it)
6. [How it works (technical)](#how-it-works-technical)
7. [Model card](#model-card)
8. [Re-training the model](#re-training-the-model)
9. [Project structure](#project-structure)
10. [Running the tests](#running-the-tests)
11. [Glossary](#glossary)

---

## What is this?

**Phishing links** lead to fake websites that steal passwords or money. Attackers register addresses designed to look trustworthy, such as `paypal-secure-login.firebaseapp.com`.

URLGuard is a **machine-learning (ML) model** that learned the patterns of phishing addresses from **235,000 real examples**, about 100,000 phishing and 135,000 legitimate. Give it any web address and it returns:
- a **phishing probability** and a verdict: *Low risk*, *Suspicious* or *Likely phishing*
- **plain-English reasons**, such as "contains a brand name" or "on a free hosting platform"
- the **letter patterns** that raised the score

It **never visits the link**. It only reads the address as text, so checking a dangerous link is completely safe.

## Results at a glance

Measured on **46,617 addresses whose domains the model had never seen during training**:

| Metric | Result | In plain words |
|---|---|---|
| **Accuracy** | **84.5%** | About 85 of every 100 addresses are classified correctly |
| **Precision** | **92.0%** | When it says "phishing", it's right 92% of the time |
| **Recall** | **69.0%** | It catches 69% of phishing addresses from the address alone |
| **False positive rate** | **4.3%** | About 4 in 100 safe sites are wrongly flagged |
| **ROC-AUC** | **0.905** | Ranks a phishing address above a safe one 90.5% of the time |
| **Recall at 1% false positives** | **60.0%** | If you only accept 1 false alarm in 100, it still catches 60% |

| ROC curves | Confusion matrix |
|---|---|
| ![ROC curves](reports/roc_curves.png) | ![Confusion matrix](reports/confusion_matrix.png) |

*In the ROC chart, the "Registrable domain" and "Final" lines lie almost on top of each other: the extra numeric features made little difference.*

All numbers come from `reports/metrics.json`, which the training script writes.

## The shortcut problem (the most important part)

A model trained on full URLs from this dataset scores **99.7% accuracy**. That sounds excellent. **It's wrong**, and finding out why is the most important result of this project.

**What I found when exploring the data:**

| Feature | Legitimate URLs | Phishing URLs |
|---|---|---|
| Start with `https://www.` | **100%** | 2.4% |
| Have a path (`/login`, `/news/...`) | **0%** | 28.4% |
| Dataset's `URLSimilarityIndex` | **always 100** | spread out |

Every legitimate example is a bare home page such as `https://www.levelup.com`. So a model learns the **shortcut** "no `https://www.`, or has a path, means phishing". That isn't a sign of phishing at all; it's how the dataset was collected. Real links almost always have paths.

**The proof:** these are real-world spot checks. Each number is the phishing probability that model gave:

| Address | Full-URL model (99.7% "accurate") | Final model |
|---|---|---|
| `https://github.com/KrishamA1` | **0.99** ✗ | 0.39 ✓ |
| `https://docs.python.org/3/library/urllib.parse.html` | **0.99** ✗ | 0.05 ✓ |
| `https://login.microsoftonline.com/common/oauth2/authorize` | **1.00** ✗ | 0.79 → allowlisted ✓ |
| `https://www.bbc.co.uk/news/technology` | 0.10 ✓ | 0.03 ✓ |
| `https://www.gov.uk/check-state-pension` | 0.06 ✓ | 0.04 ✓ |
| `http://paypal-secure-login.firebaseapp.com/verify` | 1.00 ✓ | 1.00 ✓ |
| `https://hmrc-tax-refund-claim-online.com/login` | 1.00 ✓ | 1.00 ✓ |
| `http://198.51.100.23/office365/login.php` | 1.00 ✓ | 1.00 ✓ |

**The fix:**
1. **Judge only the registrable domain**, the part someone actually registers. Paths, `https://` and `www.` are dropped, so the shortcuts are invisible to the model.
2. **Also drop subdomains.** Once `www.` is removed, legitimate examples never have subdomains either, which would be a second shortcut. The [Public Suffix List](https://publicsuffix.org/) is a public list of the points under which domains can be registered, and it also lists shared hosting platforms. Using it means `login.microsoftonline.com` becomes `microsoftonline.com`, while `paypal-secure-login.firebaseapp.com` stays whole, because `firebaseapp.com` is a shared platform and the attacker chose the part in front.
3. **Test on unseen domains.** The data is split so that no domain appears in both training and testing. Otherwise the model could simply memorise domains.

| Experiment | Accuracy | ROC-AUC | Verdict |
|---|---|---|---|
| Full URL | 99.7% | 0.999 | ❌ Learned the dataset's quirks |
| Hostname only | 87.2% | 0.923 | ❌ Still uses the subdomain shortcut |
| **Registrable domain** (final) | **84.5%** | **0.905** | ✅ Honest, and works on real links |

**Lower accuracy, but a model that actually works.** Spotting this kind of data leakage matters more than squeezing out a bigger number.

## Getting started (step by step)

You need **Python 3.10 or newer** ([python.org](https://www.python.org/downloads/); on Windows tick **"Add Python to PATH"**). **Checking URLs needs only one small package.** The trained model is included in the repo.

```bash
git clone https://github.com/KrishamA1/phishing-url-classifier.git
cd phishing-url-classifier
python -m venv venv
venv\Scripts\Activate.ps1          # Windows PowerShell   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt    # just tldextract
python -m urlguard https://github.com/KrishamA1 "http://paypal-secure-login.firebaseapp.com/verify"
```
(Or click **Code → Download ZIP** on GitHub instead of `git clone`.)

## How to use it

```bash
python -m urlguard https://example.com/login                 # one or more URLs
python -m urlguard --file links.txt                          # one URL per line
python -m urlguard --file links.txt --json > results.json    # for other tools or a SIEM
```

| Verdict | Phishing probability |
|---|---|
| **Low risk** | under 50% |
| **Suspicious** | 50–80% |
| **Likely phishing** | 80% or more |
| **Low risk (official domain)** | the domain is a brand's official one (see the allowlist below) |

Addresses are **defanged** in the output (`hxxps://evil[.]com`), so nobody clicks them by accident.

**Exit code:** `1` if any address is "Likely phishing", otherwise `0`, so it can be used in scripts and email pipelines.

## How it works (technical)

```
URL ──► registrable domain (Public Suffix List) ──► character 2–5-grams, TF-IDF ─┐
                                               └──► 13 numeric features, scaled ─┴─► logistic regression ─► probability
                                                                                                     └─► official-domain allowlist
```

- **Character n-grams.** The domain is cut into overlapping pieces of 2–5 letters (`pay`, `ypal`, `-log` and so on), weighted by **TF-IDF**, so rare and telling pieces count for more. This catches misspellings and brand stuffing without a hand-written list. The 40,000 most frequent pieces are kept.
- **Numeric features:**
  - length, digits, hyphens and dots
  - character entropy (randomness)
  - longest run of digits
  - brand names (short ones must be whole words, so `ups` isn't found in `groups`)
  - phishing words such as "login" or "verify"
  - free hosting platforms
  - IP addresses, punycode and very long names
- **Logistic regression.** A simple, transparent model: every feature has one weight, so each prediction can be **explained** by showing which pieces pushed the score up.
- **No pickle; the model is JSON.** Most ML projects save models with Python's `pickle`, but **loading a pickle can run arbitrary code**, so a tampered model file could take over your machine. URLGuard exports its weights to `models/urlguard.json`, which is only data. Scoring is reimplemented in pure Python, and the training script checks it matches scikit-learn exactly (largest difference: **3×10⁻¹⁶**). Checking URLs therefore doesn't need scikit-learn at all.
- **Allowlist layer.** A model that sees only the domain can't know who **owns** a brand name. Many phishing domains contain "microsoft", so Microsoft's real login domain, `microsoftonline.com`, scores 0.79. Real filters combine ML with reputation lists, so URLGuard overrides the verdict for about 50 official brand domains. It still shows the model's score, and the allowlist plays no part in the accuracy figures above.

## Model card

| | |
|---|---|
| **Intended use** | A first-line, explainable signal for triaging links, for example in a phishing email analyser or a SIEM. It's meant to sit **alongside** other checks, not replace them. |
| **Not for** | Being the only reason to block or allow a site, or judging content, since it never sees the page |
| **Training data** | [PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+website) (Prasad & Chandra, 2024), 235,370 unique URLs, mostly from 2023, CC BY 4.0 |
| **Evaluation** | 80/20 split **grouped by registrable domain** (seed 42), with 46,617 test URLs. Final model retrained on all data. |
| **Known biases** | The legitimate class is popular sites' home pages, so legitimate small or new sites are under-represented and more often flagged. Phishing techniques change over time. |
| **Blind spots** | Phishing on **trusted platforms** (Google Forms, SharePoint, hacked legitimate sites), where the domain looks innocent. It also can't recognise domains newly registered by attackers that use no telling words. |
| **Ethics** | The model never fetches URLs, so it can't trigger an attack or leak that you looked at a link |

## Re-training the model

```bash
pip install -r requirements-dev.txt          # scikit-learn, pandas, scipy, matplotlib
python tools/download_dataset.py             # ~15 MB from the UCI repository, into data/
python -m urlguard.train                     # ~2 minutes
```
This rewrites `models/urlguard.json`, `reports/metrics.json` and the charts. The dataset isn't stored in this repo: please download it from the source and cite it.

## Project structure
```
phishing-url-classifier/
├── urlguard/
│   ├── features.py      Registrable domain, numeric features, brand and hosting lists, allowlist
│   ├── model.py         Pure-Python scorer for the JSON model + explanations
│   ├── train.py         Experiments, training, evaluation, export, charts
│   └── cli.py           Command-line tool
├── models/urlguard.json Trained model (weights as JSON)
├── reports/             metrics.json, ROC curves, confusion matrix
├── tools/download_dataset.py
└── tests/               25 automated tests
```

## Running the tests
```bash
pip install -r requirements-dev.txt
python -m pytest -v
```
The 25 tests check:
- that the shortcut signals (scheme, `www.`, path, subdomain) can't reach the model
- Public Suffix List handling
- brand matching without false matches (`startupsgroup.com`, `pineapplestore.com`)
- that the n-gram code matches scikit-learn exactly
- that the shipped model is JSON
- that the real-world spot checks get the right verdicts, and that the allowlist works
- the command line and defanging
- a **full training run** on synthetic data, confirming the exported JSON gives the same answers as scikit-learn

## Glossary
| Term | Meaning |
|---|---|
| **Machine learning** | Software that learns patterns from examples instead of following hand-written rules |
| **Shortcut learning / data leakage** | When a model learns a quirk of how the data was collected instead of the real signal |
| **Registrable domain** | The part of an address someone registers, such as `bbc.co.uk` in `www.bbc.co.uk/news` |
| **Public Suffix List** | A public list of the points under which domains can be registered, including shared platforms like `github.io` |
| **N-gram** | A short run of characters, such as the 3-grams `pay`, `ayp` and `ypa` |
| **TF-IDF** | A weighting that boosts rare, informative pieces and shrinks common ones |
| **Logistic regression** | A simple, explainable model that turns a weighted sum into a probability |
| **Precision / recall** | Of the addresses flagged, how many were right / of the phishing, how much was caught |
| **ROC-AUC** | How well the model ranks phishing above safe, from 0.5 (coin flip) to 1.0 (perfect) |
| **Pickle** | Python's object-saving format. Loading one can run code, so it's unsafe for untrusted files. |

---
Built by [Krisham Rai](https://github.com/KrishamA1), MSc Advanced Cybersecurity, Cardiff Metropolitan University. Dataset: Prasad, A. & Chandra, S. (2024), *Computers & Security* 136, 103545, CC BY 4.0.
