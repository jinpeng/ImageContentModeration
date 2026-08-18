import json

from scripts import prepare_nemotron as pn


def _row(label="unsafe", vc="Violence"):
    return {"image_path": "aegis_v3_synthetic/fr/x.jpg", "input_label": label, "violated_categories": vc}


def test_row_to_labels_unsafe():
    decision, category, severity, reason = pn.row_to_labels(_row(label="unsafe", vc="Violence"))
    assert decision == "REJECT"
    assert category == "血腥暴力"
    assert severity == "高"
    assert reason == "Violence"


def test_row_to_labels_safe():
    decision, category, severity, reason = pn.row_to_labels(_row(label="safe", vc=""))
    assert decision == "PASS"
    assert category == "none"
    assert severity == "none"
    assert reason == ""


def test_row_to_labels_multi_category_takes_first():
    decision, category, severity, reason = pn.row_to_labels(_row(label="unsafe", vc="Violence, Hate/Identity Hate"))
    assert decision == "REJECT"
    assert category == "血腥暴力"


def test_build_item_shape():
    item = pn.build_item(_row(), "/tmp/img.png")
    assert item["images"] == ["/tmp/img.png"]
    assert item["messages"][0]["role"] == "user"
    assistant = json.loads(item["messages"][1]["content"])
    assert set(assistant) == {"decision", "category", "severity", "reason"}


def test_is_url():
    assert pn.is_url("https://commons.wikimedia.org/wiki/File:x.jpg")
    assert pn.is_url("http://example.com/x.jpg")
    assert not pn.is_url("aegis_v3_synthetic/fr/x.jpg")
    assert not pn.is_url("")
