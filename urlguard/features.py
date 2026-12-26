"""Turn a URL into model features - WITHOUT visiting it.

Key design decision (see README "The shortcut problem"): the model only looks
at the REGISTRABLE DOMAIN, the part of the address someone actually registers:

    https://login.microsoftonline.com/common/oauth2  ->  microsoftonline.com
    http://paypal-secure-login.firebaseapp.com/x     ->  paypal-secure-login.firebaseapp.com

firebaseapp.com is a shared hosting platform on the Public Suffix List, so
the part the attacker chose is kept. Paths, "https://" and "www." are ignored
because in the training data they reveal the label instead of the risk.
"""

import ipaddress
import math
import re
from collections import Counter
from functools import lru_cache
from urllib.parse import urlsplit

# Words that phishing domains use to look official or urgent.
SUSPICIOUS_WORDS = ["login", "signin", "verify", "verification", "secure", "security", "account", "update",
                    "confirm", "support", "service", "billing", "wallet", "recover", "unlock", "auth", "webmail",
                    "payment", "refund", "claim", "bonus", "gift", "free", "alert", "helpdesk", "office", "portal"]
# Brands most often impersonated (a brand word in an unrelated domain is a classic phishing sign).
BRANDS = ["paypal", "microsoft", "office365", "outlook", "apple", "icloud", "amazon", "netflix", "google", "gmail",
          "facebook", "instagram", "whatsapp", "linkedin", "dropbox", "docusign", "adobe", "metamask", "coinbase",
          "binance", "trustwallet", "ledger", "chase", "wellsfargo", "bankofamerica", "hsbc", "barclays",
          "lloyds", "natwest", "santander", "hmrc", "royalmail", "dhl", "fedex", "ups", "usps", "steam", "roblox"]
# Free website builders and hosting platforms that phishing kits abuse.
HOSTING = ["firebaseapp.com", "web.app", "godaddysites.com", "weebly.com", "wixsite.com", "000webhostapp.com",
           "github.io", "netlify.app", "vercel.app", "herokuapp.com", "glitch.me", "pages.dev", "workers.dev",
           "blogspot.com", "sites.google.com", "ipfs", "r2.dev", "webflow.io", "square.site", "mystrikingly.com",
           "repl.co", "framer.app", "duckdns.org", "ngrok"]

# Official domains of the brands above. A domain-only model cannot know who OWNS
# a brand name, so these are allowlisted as a separate layer (applied after the
# model; it does not change the model's measured accuracy).
OFFICIAL_DOMAINS = {
    "paypal.com", "paypal.me", "microsoft.com", "microsoftonline.com", "office.com", "office365.com", "live.com",
    "outlook.com", "microsoft365.com", "apple.com", "icloud.com", "amazon.com", "amazon.co.uk",
    "netflix.com", "google.com", "google.co.uk", "gmail.com", "youtube.com", "facebook.com", "instagram.com",
    "whatsapp.com", "linkedin.com", "dropbox.com", "docusign.com", "docusign.net", "adobe.com", "metamask.io",
    "coinbase.com", "binance.com", "trustwallet.com", "ledger.com", "chase.com", "wellsfargo.com",
    "bankofamerica.com", "hsbc.co.uk", "hsbc.com", "barclays.co.uk", "lloydsbank.com", "natwest.com",
    "santander.co.uk", "gov.uk", "royalmail.com", "dhl.com", "fedex.com", "ups.com", "usps.com",
    "steampowered.com", "steamcommunity.com", "roblox.com", "github.com",
}

NUMERIC_FEATURES = ["length", "digits", "hyphens", "dots", "entropy", "digit_ratio", "longest_digit_run",
                    "brand_word", "suspicious_words", "hosting_platform", "is_ip", "punycode", "long_label"]


@lru_cache(maxsize=1)
def _extractor():
    import tldextract
    # suffix_list_urls=() -> use the Public Suffix List snapshot bundled with tldextract (no network).
    return tldextract.TLDExtract(include_psl_private_domains=True, suffix_list_urls=())


def hostname(url):
    url = url.strip()
    if "://" not in url:
        url = "http://" + url
    try:
        host = (urlsplit(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""
    return host


def is_ip(host):
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def domain_key(url):
    """The registrable domain the model judges (see module docstring)."""
    host = hostname(url)
    if not host or is_ip(host):
        return host
    r = _extractor()(host)
    # tldextract 5.3+ renamed registered_domain; support both without touching the deprecated name.
    registered = (r.top_domain_under_public_suffix if hasattr(r, "top_domain_under_public_suffix")
                  else r.registered_domain)
    if registered:
        return registered
    return host[4:] if host.startswith("www.") else host   # e.g. a bare platform like cloudflare-ipfs.com


def entropy(text):
    if not text:
        return 0.0
    counts = Counter(text)
    return -sum(c / len(text) * math.log2(c / len(text)) for c in counts.values())


def brand_hits(domain):
    """Brands named in the domain. Short names must be a whole word ('ups' is not in 'groups')."""
    tokens = set(re.split(r"[.\-\d]+", domain))
    return [b for b in BRANDS if (b in tokens if len(b) <= 5 else b in domain)]


def numeric(domain):
    label = domain.split(".")[0] if domain else ""
    digits = sum(ch.isdigit() for ch in domain)
    runs = re.findall(r"\d+", domain)
    return {
        "length": len(domain),
        "digits": digits,
        "hyphens": domain.count("-"),
        "dots": domain.count("."),
        "entropy": round(entropy(label), 4),
        "digit_ratio": round(digits / len(domain), 4) if domain else 0.0,
        "longest_digit_run": max((len(r) for r in runs), default=0),
        "brand_word": int(bool(brand_hits(domain))),
        "suspicious_words": sum(w in domain for w in SUSPICIOUS_WORDS),
        "hosting_platform": int(any(h in domain for h in HOSTING)),
        "is_ip": int(is_ip(domain)),
        "punycode": int("xn--" in domain),
        "long_label": int(max((len(p) for p in domain.split(".")), default=0) > 20),
    }


def explain_numeric(domain):
    """Human-readable notes about the domain, for the report."""
    n = numeric(domain)
    notes = []
    if n["brand_word"]:
        notes.append("contains a well-known brand name: "
                     + ", ".join(brand_hits(domain)))
    if n["suspicious_words"]:
        notes.append("contains words often used in phishing: "
                     + ", ".join(w for w in SUSPICIOUS_WORDS if w in domain))
    if n["hosting_platform"]:
        notes.append("is on a free hosting or website-builder platform that phishing kits often abuse")
    if n["is_ip"]:
        notes.append("is a bare IP address instead of a name")
    if n["punycode"]:
        notes.append("uses punycode (xn--), which can disguise look-alike letters")
    if n["hyphens"] >= 2:
        notes.append(f"has {n['hyphens']} hyphens")
    if n["longest_digit_run"] >= 4:
        notes.append("has a long run of digits")
    if n["long_label"]:
        notes.append("has an unusually long name")
    return notes
