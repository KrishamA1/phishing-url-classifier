"""Train a small model from scratch on synthetic data and check the export is exact."""

import json
import random

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("matplotlib")

from urlguard import train  # noqa: E402
from urlguard.model import Model  # noqa: E402

WORDS = ["garden", "river", "maple", "harbour", "violet", "stone", "cloud", "pixel", "orbit", "cedar", "lunar"]


def synthetic_csv(path, n=1200):
    rng = random.Random(0)
    rows = ["URL,label"]
    for i in range(n):
        if i % 2:
            rows.append(f"https://www.{rng.choice(WORDS)}{rng.choice(WORDS)}{i}.com,1")
        else:
            brand = rng.choice(["paypal", "microsoft", "netflix", "apple"])
            rows.append(f"http://{brand}-secure-login-{i}.web.app/verify,0")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_training_pipeline_end_to_end(tmp_path):
    data, model_path, reports = tmp_path / "d.csv", tmp_path / "m.json", tmp_path / "reports"
    synthetic_csv(data)
    report = train.main(["--data", str(data), "--model", str(model_path), "--reports", str(reports)])
    assert report["export_max_difference"] < 1e-6                  # JSON scorer == scikit-learn
    assert set(report["experiments"]) == {"Full URL (shortcut)", "Hostname (shortcut)", "Registrable domain"}
    assert report["final"]["roc_auc"] > 0.95                         # trivially separable synthetic data
    assert (reports / "roc_curves.png").exists() and (reports / "confusion_matrix.png").exists()
    assert json.loads((reports / "metrics.json").read_text())["bias"]["legit_https_www_share"] == 1.0
    assert Model.load(model_path).score("http://paypal-secure-login-99999.web.app")["probability"] > 0.5
