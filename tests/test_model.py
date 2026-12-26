import json

import pytest

from urlguard.cli import main
from urlguard.model import DEFAULT_MODEL, Model, char_wb_ngrams, top_signals, verdict

SAFE = ["https://www.bbc.co.uk/news/technology", "https://docs.python.org/3/library/urllib.parse.html",
        "https://www.cardiffmet.ac.uk/study/postgraduate", "https://www.gov.uk/check-state-pension"]
PHISHY = ["http://paypal-secure-login.firebaseapp.com/verify", "https://metamask-wallet-restore.godaddysites.com",
          "https://hmrc-tax-refund-claim-online.com/login", "http://198.51.100.23/office365/login.php"]


@pytest.fixture(scope="module")
def model():
    return Model.load(DEFAULT_MODEL)


def test_char_ngrams_match_scikit_learn():
    sklearn = pytest.importorskip("sklearn.feature_extraction.text")
    analyzer = sklearn.TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5)).build_analyzer()
    for text in ["paypal-login.web.app", "a", "ab", "bbc.co.uk"]:
        assert char_wb_ngrams(text) == analyzer(text)


def test_shipped_model_is_json_not_pickle():
    data = json.loads(DEFAULT_MODEL.read_text(encoding="utf-8"))
    assert data["format"] == 1 and len(data["vocab"]) > 1000
    assert "PhiUSIIL" in data["meta"]["dataset"]


@pytest.mark.parametrize("url", SAFE)
def test_real_sites_with_paths_are_low_risk(model, url):
    assert model.score(url)["verdict"] == "Low risk"


@pytest.mark.parametrize("url", PHISHY)
def test_phishing_patterns_are_flagged(model, url):
    assert model.score(url)["verdict"] == "Likely phishing"


def test_allowlist_overrides_but_keeps_the_score(model):
    r = model.score("https://login.microsoftonline.com/common/oauth2")
    assert r["allowlisted"] and r["verdict"] == "Low risk (official domain)"
    assert 0 <= r["probability"] <= 1


def test_explanations(model):
    r = model.score(PHISHY[0])
    up, _ = top_signals(r)
    assert up and all(v > 0 for _, v in up)
    assert any("paypal" in n for n in r["notes"])


def test_verdict_bands():
    assert verdict(0.95) == "Likely phishing" and verdict(0.6) == "Suspicious" and verdict(0.1) == "Low risk"


def test_cli(capsys, tmp_path):
    assert main([SAFE[0], "--no-colour"]) == 0
    assert "hxxps://www[.]bbc[.]co[.]uk" in capsys.readouterr().out          # output is defanged
    f = tmp_path / "urls.txt"
    f.write_text("# list\n" + "\n".join(PHISHY) + "\n", encoding="utf-8")
    assert main(["--file", str(f), "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert len(data) == 4 and all(d["verdict"] == "Likely phishing" for d in data)
    assert main(["x.com", "--model", str(tmp_path / "missing.json")]) == 2
