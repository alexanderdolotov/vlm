import io

import pytest
from PIL import Image

import backends
from classify import image_bytes, parse_label, sample


@pytest.mark.parametrize("reply, expected", [
    ('{"label": "dent"}', "dent"),
    ('```json\n{"label": "Glass_Shatter"}\n```', "glass shatter"),
    ("I think this is a tire flat.", "tire flat"),
    ("Either a dent or a scratch.", "invalid"),
    ('{"label": "rust"}', "invalid"),
    ("", "invalid"),
])
def test_parse_label(reply, expected):
    assert parse_label(reply) == expected


def test_sample_caps_each_class_within_one_split():
    rows = [{"split": s, "label": l, "file": f"{s}{l}{i}"}
            for s in ("val", "test") for l in ("dent", "crack") for i in range(5)]
    chosen = sample(rows, "val", per_class=2)
    assert sorted(r["label"] for r in chosen) == ["crack", "crack", "dent", "dent"]
    assert {r["split"] for r in chosen} == {"val"}
    assert chosen == sample(rows, "val", per_class=2)


def test_each_backend_attaches_the_image(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    for name in backends.BACKENDS:
        url, _, body = backends.build_request(name, "m", "question", b"jpeg")
        assert url.startswith("http")
        assert "anBlZw==" in str(body)  # base64 of b"jpeg"


def test_upscale_enlarges_only_small_images(tmp_path):
    path = tmp_path / "a.jpg"
    Image.new("RGB", (100, 50), "gray").save(path)
    assert image_bytes(path) == path.read_bytes()
    assert image_bytes(path, 80) == path.read_bytes()
    assert Image.open(io.BytesIO(image_bytes(path, 400))).size == (400, 200)


def test_image_is_sent_before_the_text(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    _, _, body = backends.build_request("openrouter", "m", "question", b"jpeg")
    assert [part["type"] for part in body["messages"][0]["content"]] == ["image_url", "text"]


def test_openrouter_refuses_providers_that_keep_data(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    _, _, body = backends.build_request("openrouter", "m", "question", b"jpeg")
    assert body["provider"] == {"data_collection": "deny"}
