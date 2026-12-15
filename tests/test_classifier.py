"""Cascade integration of the local classifier, with a fake (no torch needed)."""

import pandas as pd

from ai.cache import MerchantCache
from ai.categorize import categorize_keys
from ai.rules import RuleStore
from eval.run_eval import threshold_sweep


class FakeClassifier:
    def __init__(self, answers: dict[str, tuple[str, float]]) -> None:
        self.answers = answers
        self.calls: list[list[str]] = []

    def predict(self, keys):
        self.calls.append(list(keys))
        return [self.answers.get(k, ("Autre", 0.1)) for k in keys]


class ExplodingClient:
    """Any API use fails the test."""

    def __getattr__(self, name):
        raise AssertionError("the API must not be called")


def _stores(tmp_path):
    return MerchantCache(path=tmp_path / "c.json"), RuleStore(path=tmp_path / "r.json")


def test_confident_model_answers_skip_the_llm_and_are_cached(tmp_path):
    cache, rules = _stores(tmp_path)
    clf = FakeClassifier({"ADONIS": ("Épicerie", 0.95)})
    out = categorize_keys(["ADONIS"], cache, rules, client=ExplodingClient(), classifier=clf)
    assert (out["ADONIS"].category, out["ADONIS"].source) == ("Épicerie", "model")
    assert not out["ADONIS"].needs_review
    assert cache.get("ADONIS")["source"] == "model"


def test_low_confidence_falls_through_to_the_llm_path(tmp_path):
    cache, rules = _stores(tmp_path)
    clf = FakeClassifier({"MYSTERY": ("Achats", 0.4)})
    out = categorize_keys(["MYSTERY"], cache, rules, use_llm=False, classifier=clf)
    assert out["MYSTERY"].source == "fallback"
    assert cache.get("MYSTERY") is None


def test_cache_and_rules_run_before_the_model(tmp_path):
    cache, rules = _stores(tmp_path)
    cache.set("A", "Transport", 1.0, "user")
    rules.add("B", "Santé", source="user")
    clf = FakeClassifier({})
    out = categorize_keys(["A", "B"], cache, rules, use_llm=False, classifier=clf)
    assert (out["A"].source, out["B"].source) == ("cache", "rule")
    assert clf.calls == []  # nothing left for the model to see


def test_custom_threshold_is_respected(tmp_path):
    cache, rules = _stores(tmp_path)
    clf = FakeClassifier({"X": ("Loisirs", 0.6)})
    out = categorize_keys(["X"], cache, rules, use_llm=False, classifier=clf, classifier_threshold=0.5)
    assert out["X"].source == "model"


def test_threshold_sweep_reports_coverage_and_accuracy():
    clf = FakeClassifier({"A": ("Achats", 0.99), "B": ("Santé", 0.6), "C": ("Loisirs", 0.9)})
    test = pd.DataFrame({"merchant_key": ["A", "B", "C"], "category": ["Achats", "Autre", "Loisirs"]})
    rows = {t: (n, acc) for t, n, acc in threshold_sweep(clf, test, thresholds=(0.5, 0.8, 0.995))}
    assert rows[0.5] == (3, 2 / 3)
    assert rows[0.8] == (2, 1.0)
    assert rows[0.995] == (0, None)
