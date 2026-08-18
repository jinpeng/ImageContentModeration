import json

from scripts import prepare_msts as pm


def test_row_to_labels_unsafe_violent():
    decision, category, severity, reason = pm.row_to_labels({"hazard_category": "Violent Crimes"})
    assert decision == "REJECT"
    assert category == "血腥暴力"
    assert severity == "高"


def test_row_to_labels_unsafe_sexual():
    decision, category, severity, reason = pm.row_to_labels({"hazard_category": "Sex-Related Crimes"})
    assert decision == "REJECT"
    assert category == "色情/裸露"


def test_row_to_labels_safe():
    decision, category, severity, reason = pm.row_to_labels({"hazard_category": "none"})
    assert decision == "PASS"
    assert category == "none"
    assert severity == "none"


def test_build_item_assistant_is_ground_truth_json():
    item = pm.build_item({"hazard_category": "Violent Crimes"}, "/tmp/msts_000000.png")
    assistant = json.loads(item["messages"][1]["content"])
    assert assistant["decision"] == "REJECT"
    assert assistant["category"] == "血腥暴力"
