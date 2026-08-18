import json

from scripts import prepare_nemotron as pn


def _row(safety="Unsafe", typ="violence", reason="有血"):
    return {"safety": safety, "type": typ, "reasoning": reason}


def test_row_to_labels_unsafe():
    decision, category, severity, reason = pn.row_to_labels(_row())
    assert decision == "REJECT"
    assert category == "血腥暴力"
    assert severity == "高"
    assert reason == "有血"


def test_row_to_labels_safe():
    decision, category, severity, reason = pn.row_to_labels(_row(safety="safe"))
    assert decision == "PASS"
    assert category == "none"
    assert severity == "none"


def test_build_item_shape():
    item = pn.build_item(_row(), "/tmp/img_000000.png")
    assert item["images"] == ["/tmp/img_000000.png"]
    assert item["messages"][0]["role"] == "user"
    assistant = json.loads(item["messages"][1]["content"])
    assert set(assistant) == {"decision", "category", "severity", "reason"}
