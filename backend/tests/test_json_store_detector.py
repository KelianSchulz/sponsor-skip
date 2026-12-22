from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess

import pytest

import json_store_detector
import ml_detector
import store_detector

BACKEND_DIR = Path(__file__).resolve().parent.parent
STOCK_PYTHON = Path("/usr/bin/python3")


def _make_snippet(text: str, start: float, duration: float = 3.0) -> dict:
    return {"text": text, "start": start, "duration": duration}


def _assert_segments_equal(actual: list[dict], expected: list[dict], tol: float = 1e-9) -> None:
    assert len(actual) == len(expected), f"segment count mismatch: {actual} != {expected}"
    for got, want in zip(actual, expected):
        assert math.isclose(got["start"], want["start"], rel_tol=0.0, abs_tol=tol)
        assert math.isclose(got["end"], want["end"], rel_tol=0.0, abs_tol=tol)


def _english_midroll_snippets() -> list[dict]:
    """English transcript with normal intro, mid-roll sponsor + CTA, and trailing content."""
    lines = [
        ("Welcome back to the channel where we build a custom wooden desk.", 0.0),
        ("First we measure the oak boards and cut them to exact length.", 4.0),
        ("Make sure your table saw fence is square before making any cuts.", 8.0),
        ("Now we glue the panels together and clamp them overnight.", 12.0),
        ("Before we sand the tabletop I want to tell you about today's sponsor.", 100.0),
        ("This video is sponsored by NordVPN, the best VPN for staying safe online.", 104.0),
        ("Whether you travel or work from coffee shops NordVPN encrypts your connection.", 108.0),
        ("You can also switch your virtual location with a single click on any device.", 112.0),
        ("Go to nordvpn.com/woodwork or click the link in the description below.", 116.0),
        ("Use my promo code WOODWORK to get 70% off a two year plan plus four free months.", 120.0),
        ("Thanks again to NordVPN for sponsoring today's video.", 124.0),
        ("Now let's get back to the build and start sanding with 120 grit sandpaper.", 130.0),
        ("Always sand along the grain so you do not leave cross-grain scratches.", 134.0),
        ("Finally we apply two coats of matte polyurethane finish.", 138.0),
        ("Thanks for watching and subscribe for next week's woodworking project.", 142.0),
    ]
    snippets = []
    for text, start in lines:
        snippets.append(_make_snippet(text, start, duration=3.8))
    return snippets


def _english_early_pause_snippets() -> list[dict]:
    """Early (< 30 s) English sponsor read followed by a >= 4.5 s music pause and video start."""
    lines = [
        ("This video is brought to you by Squarespace, today's video sponsor.", 0.0, 3.8),
        ("Squarespace makes it easy to build a beautiful website or online store.", 4.0, 3.8),
        ("Pick a template, customize your fonts and colors, and publish in minutes.", 8.0, 3.8),
        ("Go to squarespace.com/builder to start your free trial today.", 12.0, 3.8),
        ("Again that link is down in the description to support the channel.", 16.0, 3.8),
        ("[Music]", 20.2, 4.0),
        ("Welcome back everyone, today we build a website design showcase on our channel.", 24.8, 3.8),
        ("Let's check out the code link in the editor and review these templates.", 28.8, 3.8),
        ("Now let's talk about layout spacing and typography details.", 32.8, 3.8),
    ]
    snippets = []
    for text, start, duration in lines:
        snippets.append(_make_snippet(text, start, duration=duration))
    return snippets


def _german_sponsor_snippets() -> list[dict]:
    """German transcript with normal intro, mid-roll sponsor read, and normal outro."""
    lines = [
        ("Hallo und herzlich willkommen zu einem neuen Video auf diesem Kanal.", 0.0),
        ("Heute schauen wir uns die neue Grafikkarte im Benchmark Vergleich an.", 4.0),
        ("Dafür haben wir fünf aktuelle Spiele in 4K Auflösung getestet.", 8.0),
        ("Bevor wir zu den Ergebnissen kommen, ein kurzer Hinweis zu unserem Sponsor.", 80.0),
        ("Dieses Video wird gesponsert von NordVPN, unserem heutigen Werbepartner.", 84.0),
        ("Mit NordVPN schützt ihr eure Daten im öffentlichen WLAN ganz einfach per Klick.", 88.0),
        ("Ihr könnt außerdem euren virtuellen Standort sicher auf jedem Gerät wechseln.", 92.0),
        ("Klickt dafür einfach auf den Link unten in der Videobeschreibung.", 96.0),
        ("Mit meinem Rabattcode TECHDE bekommt ihr 70 Prozent Rabatt und vier Monate gratis.", 100.0),
        ("Vielen Dank an NordVPN fürs Sponsern dieses Videos. Werbung Ende.", 104.0),
        ("Kommen wir jetzt direkt zu den ersten Messwerten im Spieltest.", 112.0),
        ("Bei voller Detailstufe erreicht die Karte stabile neunzig Bilder pro Sekunde.", 116.0),
        ("Der Stromverbrauch liegt dabei deutlich unter dem Vorgängermodell.", 120.0),
    ]
    snippets = []
    for text, start in lines:
        snippets.append(_make_snippet(text, start, duration=3.8))
    return snippets


def _other_language_snippets() -> list[dict]:
    """Transcript for non-EN/non-DE language routed to keyword-v8."""
    lines = [
        ("Hola amigos, bienvenidos al canal hoy vamos a cocinar pasta.", 0.0),
        ("Este video es sponsored by CocinaPro para todos los chefs.", 50.0),
        ("Tienen cuchillos de acero muy buenos para tu cocina diaria.", 54.0),
        ("Usa promo code CHEF20 en el link in the description.", 64.0),
        ("Ahora seguimos cortando los tomates frescos para la salsa.", 76.0),
    ]
    snippets = []
    for text, start in lines:
        snippets.append(_make_snippet(text, start, duration=3.5))
    return snippets


def test_parity_english_midroll_sponsor_with_cta_and_trailing_content():
    snippets = _english_midroll_snippets()
    expected = store_detector.detect_segments(snippets, "en", video_duration=600.0)
    result = json_store_detector.detect_with_method(snippets, "en", video_duration=600.0)

    assert result["method"] == "ml-v9"
    assert len(result["segments"]) >= 1
    _assert_segments_equal(result["segments"], expected)

    # Language tags like "en-US" normalize to "en".
    tagged = json_store_detector.detect_with_method(snippets, "en-US", video_duration=600.0)
    assert tagged["method"] == "ml-v9"
    _assert_segments_equal(tagged["segments"], expected)


def test_parity_english_per_snippet_probabilities_match_ml_detector():
    snippets = _english_midroll_snippets()
    joblib_model = ml_detector.load_model()
    json_model = json_store_detector.load_json_model("en")

    expected_probs, _, _ = ml_detector._score_compact_bundle(snippets, joblib_model, video_duration=600.0)
    texts = json_store_detector.build_snippet_texts(snippets, context_snippets=json_model["context_snippets"])
    anchor_hits = ml_detector.keyword_detector.find_anchor_hits(snippets)
    transitions = ml_detector.keyword_detector.find_transition_indices(snippets)
    extra_rows = ml_detector.extra_features.compute_extra_features(
        snippets,
        anchor_hits,
        video_duration=600.0,
        causal=False,
        prox_mode=json_model["prox_after_intro_mode"],
        transition_indices=transitions,
    )

    for index in range(len(texts)):
        got_prob = json_store_detector.score_snippet_prob(texts[index], json_model, extra_row=extra_rows[index])
        assert math.isclose(got_prob, expected_probs[index], rel_tol=0.0, abs_tol=1e-9)


def test_parity_english_early_sponsor_with_music_pause_cut():
    snippets = _english_early_pause_snippets()
    expected = store_detector.detect_segments(snippets, "en", video_duration=300.0)
    actual = json_store_detector.detect_segments(snippets, "en", video_duration=300.0)

    assert len(actual) == 1
    assert actual[0]["start"] < 30.0
    # 5.0 s pause between 19.8 s (end of last ad line) and 24.8 s triggers early_pause_cut_seconds=4.5.
    assert math.isclose(actual[0]["end"], 19.8, rel_tol=0.0, abs_tol=1e-9)
    _assert_segments_equal(actual, expected)

    # Confirm the pause guard actually changed the end boundary (without it, HMM extends past 24.8 s).
    model_without_pause_cut = dict(json_store_detector.load_json_model("en"))
    model_without_pause_cut["early_pause_cut_seconds"] = None
    uncut = json_store_detector.detect_segments_with_json_model(
        snippets, model_without_pause_cut, video_duration=300.0
    )
    assert uncut[0]["end"] > 24.8


def test_parity_german_sponsor_read_hmm():
    snippets = _german_sponsor_snippets()
    expected = store_detector.detect_segments(snippets, "de", video_duration=400.0)
    result = json_store_detector.detect_with_method(snippets, "de", video_duration=400.0)

    assert result["method"] == "ml-de-v8"
    assert len(result["segments"]) >= 1
    _assert_segments_equal(result["segments"], expected)

    # Also check per-snippet probability parity against ml-de-v8.joblib.
    joblib_model = ml_detector.load_de_model()
    json_model = json_store_detector.load_json_model("de")
    expected_probs, _, _ = ml_detector._score_compact_bundle(snippets, joblib_model, video_duration=400.0)
    texts = json_store_detector.build_snippet_texts(snippets, context_snippets=json_model["context_snippets"])
    for index in range(len(texts)):
        got_prob = json_store_detector.score_snippet_prob(texts[index], json_model)
        assert math.isclose(got_prob, expected_probs[index], rel_tol=0.0, abs_tol=1e-9)

    tagged = json_store_detector.detect_with_method(snippets, "de-DE", video_duration=400.0)
    assert tagged["method"] == "ml-de-v8"
    _assert_segments_equal(tagged["segments"], expected)


@pytest.mark.parametrize("lang", ["fr", "es", "fr-CA", "es-ES"])
def test_parity_other_languages_route_to_keyword_v8(lang):
    snippets = _other_language_snippets()
    expected = store_detector.detect_segments(snippets, lang.split("-")[0], video_duration=200.0)
    result = json_store_detector.detect_with_method(snippets, lang, video_duration=200.0)

    assert json_store_detector.choose_method_name(lang) == "keyword-v8"
    assert result["method"] == "keyword-v8"
    assert len(result["segments"]) == 1
    _assert_segments_equal(result["segments"], expected)


def test_parity_explicit_youtube_sponsor_chapters_en_and_de():
    en_snippets = [
        _make_snippet("Welcome to our camera test video.", 0.0),
        _make_snippet("Here is a quick word about a helpful tool.", 122.0),
        _make_snippet("It saves hours of editing work every week.", 135.0),
        _make_snippet("Now let's compare low light photos.", 182.0),
    ]
    en_chapters = [
        {"title": "Intro", "start": 0.0, "end": 120.0},
        {"title": "Sponsor", "start": 120.0, "end": 180.0},
        {"title": "Camera Test", "start": 180.0, "end": 300.0},
    ]
    en_expected = store_detector.detect_segments(en_snippets, "en", chapters=en_chapters, video_duration=300.0)
    en_actual = json_store_detector.detect_segments(en_snippets, "en", chapters=en_chapters, video_duration=300.0)
    assert len(en_actual) == 1
    assert en_actual[0]["start"] == 120.0
    _assert_segments_equal(en_actual, en_expected)

    de_snippets = [
        _make_snippet("Willkommen zum Vergleich zweier Kopfhörer.", 0.0),
        _make_snippet("Hier zeigen wir kurz ein praktisches Produkt.", 92.0),
        _make_snippet("Der Klang ist im Alltag sehr angenehm.", 105.0),
        _make_snippet("Weiter geht es mit dem Akkutest.", 152.0),
    ]
    de_chapters = [
        {"title": "Einleitung", "start": 0.0, "end": 90.0},
        {"title": "Werbung", "start": 90.0, "end": 150.0},
        {"title": "Akkutest", "start": 150.0, "end": 260.0},
    ]
    de_expected = store_detector.detect_segments(de_snippets, "de", chapters=de_chapters, video_duration=260.0)
    de_actual = json_store_detector.detect_segments(de_snippets, "de", chapters=de_chapters, video_duration=260.0)
    assert len(de_actual) == 1
    assert de_actual[0]["start"] == 90.0
    _assert_segments_equal(de_actual, de_expected)


def test_parity_empty_snippets_and_negation():
    for lang in ("en", "de", "fr"):
        expected_empty = store_detector.detect_segments([], lang)
        actual_empty = json_store_detector.detect_segments([], lang)
        assert actual_empty == expected_empty == []

    negation_snippets = [
        _make_snippet("Before we begin, this video is not sponsored by any brand.", 0.0),
        _make_snippet("I bought all of these headphones with my own money.", 4.0),
        _make_snippet("There is no sponsor and nobody paid for this review.", 8.0),
        _make_snippet("Let's look at the frequency response graph first.", 12.0),
    ]
    for lang in ("en", "es"):
        expected_neg = store_detector.detect_segments(negation_snippets, lang, video_duration=120.0)
        actual_neg = json_store_detector.detect_segments(negation_snippets, lang, video_duration=120.0)
        assert actual_neg == expected_neg == []


def test_tokenize_and_tfidf_scoring_helpers():
    assert json_store_detector.tokenize_like_sklearn("") == []
    assert json_store_detector.tokenize_like_sklearn("I a! Hello, über-cool 20% off.") == [
        "hello",
        "über",
        "cool",
        "20",
        "off",
    ]

    tiny_model = {
        "intercept": -1.5,
        "features": {
            "nordvpn": [2.0, 3.0],
            "promo": [1.5, 2.0],
            "nordvpn promo": [4.0, 5.0],
        },
        "extra_weights": {
            "pos_rel": 0.5,
            "prox_after_intro": 2.0,
        },
    }
    assert json_store_detector.score_tfidf_logit("", tiny_model) == -1.5
    assert json_store_detector.score_tfidf_logit("unseen words only", tiny_model) == -1.5

    # Manual calculation for "NordVPN promo": unigrams + bigram each have tf=1.
    tfidf_vec = [2.0, 1.5, 4.0]
    coefs = [3.0, 2.0, 5.0]
    norm = math.sqrt(sum(v * v for v in tfidf_vec))
    expected_logit = sum(v * c for v, c in zip(tfidf_vec, coefs)) / norm - 1.5
    assert math.isclose(json_store_detector.score_tfidf_logit("NordVPN promo!", tiny_model), expected_logit, abs_tol=1e-12)

    extra_row = [0.4, 0.0, 1.0, 0.0, 0.75, 0.0, 0.0, 0.0]
    expected_prob = 1.0 / (1.0 + math.exp(-(expected_logit + 0.4 * 0.5 + 0.75 * 2.0)))
    got_prob = json_store_detector.score_snippet_prob("NordVPN promo!", tiny_model, extra_row=extra_row)
    assert math.isclose(got_prob, expected_prob, abs_tol=1e-12)


def test_anchors_decoder_and_transition_cut_with_synthetic_json_model():
    synthetic_model = {
        "method": "ml-synth",
        "intercept": -3.0,
        "threshold": 0.5,
        "context_snippets": 0,
        "max_gap_seconds": 10.0,
        "min_segment_seconds": 10.0,
        "max_snippet_duration": 4.0,
        "right_lookahead_snippets": 0,
        "right_trim_threshold": 0.0,
        "right_trim_max_steps": 0,
        "end_offset_seconds": 0.0,
        "use_extra_features": False,
        "decoder": "anchors",
        "use_anchor_boundaries": True,
        "cta_cap_seconds": 10.0,
        "cta_cap_early_seconds": 2.0,
        "transition_cut": "early",
        "use_chapters": False,
        "features": {
            "sponsored": [1.0, 6.0],
            "product": [1.0, 6.0],
            "code": [1.0, 6.0],
            "welcome": [1.0, 6.0],
            "video": [1.0, 6.0],
        },
    }
    snippets = [
        _make_snippet("this video is sponsored by Acme", 0.0, 4.0),
        _make_snippet("great product features here", 4.0, 4.0),
        _make_snippet("use code SAVE today", 8.0, 4.0),
        _make_snippet("welcome back to the channel", 13.0, 4.0),
        _make_snippet("product review video continues", 17.0, 4.0),
    ]
    segments = json_store_detector.detect_segments_with_json_model(snippets, synthetic_model)
    # Early segment starts at 0.0, CTA ends at 12.0, transition at 13.0 cuts end to 13.0.
    assert segments == [{"start": 0.0, "end": 13.0}]


def test_missing_model_and_choose_method_fallback(monkeypatch, tmp_path):
    missing_en = tmp_path / "missing-en.json"
    missing_de = tmp_path / "missing-de.json"
    monkeypatch.setattr(json_store_detector, "EN_JSON_MODEL_PATH", missing_en)
    monkeypatch.setattr(json_store_detector, "DE_JSON_MODEL_PATH", missing_de)

    assert json_store_detector.choose_method_name("en") == "keyword-v8"
    assert json_store_detector.choose_method_name("de") == "keyword-v8"

    with pytest.raises(FileNotFoundError):
        json_store_detector.load_json_model("en")
    with pytest.raises(FileNotFoundError):
        json_store_detector.load_json_model("de")
    with pytest.raises(FileNotFoundError):
        json_store_detector.load_json_model("fr")

    # detect_with_method gracefully falls back to keyword-v8 when JSON models are absent.
    fallback = json_store_detector.detect_with_method(_english_midroll_snippets(), "en")
    assert fallback["method"] == "keyword-v8"
    assert len(fallback["segments"]) >= 1


def test_zero_dependency_stock_macos_python3_execution():
    if not STOCK_PYTHON.exists():
        pytest.skip("/usr/bin/python3 not available")

    payload = {
        "en": _english_midroll_snippets(),
        "de": _german_sponsor_snippets(),
        "es": _other_language_snippets(),
    }
    script = (
        "import json, sys\n"
        "import json_store_detector\n"
        "for forbidden in ('numpy', 'joblib', 'sklearn', 'torch', 'fastapi'):\n"
        "    assert forbidden not in sys.modules, f'unexpected import: {forbidden}'\n"
        "data = json.loads(sys.stdin.read())\n"
        "out = {\n"
        "    'en': json_store_detector.detect_with_method(data['en'], 'en', video_duration=600.0),\n"
        "    'de': json_store_detector.detect_with_method(data['de'], 'de', video_duration=400.0),\n"
        "    'es': json_store_detector.detect_with_method(data['es'], 'es', video_duration=200.0),\n"
        "}\n"
        "print(json.dumps(out))\n"
    )
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONPATH": str(BACKEND_DIR)}
    proc = subprocess.run(
        [str(STOCK_PYTHON), "-c", script],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stock python failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"

    results = json.loads(proc.stdout)
    assert results["en"]["method"] == "ml-v9"
    assert results["de"]["method"] == "ml-de-v8"
    assert results["es"]["method"] == "keyword-v8"
    assert len(results["en"]["segments"]) >= 1
    assert len(results["de"]["segments"]) >= 1
    assert len(results["es"]["segments"]) == 1

    # Stock Python 3.9 results must also match store_detector.py exactly.
    _assert_segments_equal(
        results["en"]["segments"],
        store_detector.detect_segments(payload["en"], "en", video_duration=600.0),
    )
    _assert_segments_equal(
        results["de"]["segments"],
        store_detector.detect_segments(payload["de"], "de", video_duration=400.0),
    )
    _assert_segments_equal(
        results["es"]["segments"],
        store_detector.detect_segments(payload["es"], "es", video_duration=200.0),
    )
