"""Check URLs from the command line.

    python -m urlguard https://example.com/login
    python -m urlguard --file urls.txt --json
"""

import argparse
import json
import sys

from .model import DEFAULT_MODEL, Model, top_signals

COLOURS = {"Likely phishing": "\033[91m", "Suspicious": "\033[93m"}


def defang(url):
    return url.replace("http", "hxxp", 1).replace(".", "[.]")


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="urlguard", description="Machine-learning phishing URL check. "
                                "URLs are analysed as text and never visited.")
    p.add_argument("urls", nargs="*", help="URLs to check")
    p.add_argument("--file", help="read URLs from a file, one per line")
    p.add_argument("--json", action="store_true", help="print results as JSON")
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="model file (JSON)")
    p.add_argument("--no-colour", action="store_true")
    args = p.parse_args(argv)

    urls = list(args.urls)
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            urls += [l.strip() for l in f if l.strip() and not l.startswith("#")]
    if not urls:
        p.error("give at least one URL (or --file)")
    try:
        model = Model.load(args.model)
    except FileNotFoundError:
        print(f"error: model not found at {args.model}. Train one with: python -m urlguard.train", file=sys.stderr)
        return 2

    results = [model.score(u) for u in urls]
    if args.json:
        out = []
        for r in results:
            up, down = top_signals(r)
            out.append({"url": r["url"], "domain": r["domain"], "probability": round(r["probability"], 4),
                        "verdict": r["verdict"], "allowlisted": r["allowlisted"], "notes": r["notes"],
                        "signals_towards_phishing": up, "signals_towards_safe": down})
        print(json.dumps(out, indent=2))
    else:
        colour = not args.no_colour and sys.stdout.isatty()
        for r in results:
            c = COLOURS.get(r["verdict"], "\033[92m") if colour else ""
            reset = "\033[0m" if colour else ""
            up, _ = top_signals(r, 4)
            print(f"\n{defang(r['url'])}")
            print(f"  Domain judged : {r['domain'] or '(none)'}")
            print(f"  Verdict       : {c}{r['verdict']}{reset}  (phishing probability {r['probability']:.0%})")
            for note in r["notes"]:
                print(f"  • {note}")
            if up and not r["allowlisted"]:
                print("  Patterns that raised the score: " + ", ".join(f"'{g}'" for g, _ in up))
        print("\nThis is a statistical estimate from the address alone. A low score does not prove a site is safe.")
    return 1 if any(r["verdict"] == "Likely phishing" for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
