import json

from scripts.lib.prompts import build_user_content, build_assistant_content


def test_user_content_starts_with_image_token():
    assert build_user_content().startswith("<image>")


def test_user_content_contains_decision_field():
    assert '"decision"' in build_user_content()


def test_assistant_content_is_valid_json():
    obj = json.loads(build_assistant_content("REJECT", "血腥暴力", "高", "有血"))
    assert obj["decision"] == "REJECT"
    assert obj["category"] == "血腥暴力"
    assert obj["severity"] == "高"
    assert obj["reason"] == "有血"
