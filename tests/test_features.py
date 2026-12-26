import pytest

from urlguard.features import brand_hits, domain_key, explain_numeric, numeric


@pytest.mark.parametrize("url,expected", [
    ("https://login.microsoftonline.com/common/oauth2", "microsoftonline.com"),   # subdomain ignored
    ("https://www.bbc.co.uk/news/technology", "bbc.co.uk"),                     # www, path ignored; co.uk
    ("http://paypal-secure-login.firebaseapp.com/verify", "paypal-secure-login.firebaseapp.com"),  # PSL private
    ("https://krishama1.github.io/", "krishama1.github.io"),
    ("http://198.51.100.23/office365/login.php", "198.51.100.23"),             # IP kept as is
    ("cardiffmet.ac.uk", "cardiffmet.ac.uk"),                                   # no scheme
    ("https://cloudflare-ipfs.com/ipfs/abc", "cloudflare-ipfs.com"),           # bare platform
])
def test_domain_key(url, expected):
    assert domain_key(url) == expected


def test_scheme_path_and_www_do_not_change_the_input():
    # The dataset's shortcut signals must be invisible to the model.
    variants = ["https://www.example-shop.com", "http://example-shop.com/login?x=1", "example-shop.com/a/b/c"]
    assert {domain_key(v) for v in variants} == {"example-shop.com"}


def test_short_brand_names_need_a_whole_word():
    assert brand_hits("ups-parcel-redelivery.com") == ["ups"]
    assert brand_hits("startupsgroup.com") == []          # 'ups' inside another word
    assert brand_hits("pineapplestore.com") == []         # 'apple' inside another word
    assert brand_hits("paypalsecure.net") == ["paypal"]   # long brand names match anywhere


def test_numeric_features_and_notes():
    n = numeric("secure-paypal-verify-2024.web.app")
    assert n["hyphens"] == 3 and n["brand_word"] == 1 and n["suspicious_words"] >= 2
    assert n["hosting_platform"] == 1 and n["longest_digit_run"] == 4
    notes = " ".join(explain_numeric("secure-paypal-verify-2024.web.app"))
    assert "paypal" in notes and "hosting" in notes
    assert explain_numeric("bbc.co.uk") == []
