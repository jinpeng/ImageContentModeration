from scripts.lib.json_parser import extract_json, normalize_decision


def test_extract_plain_json():
    obj = extract_json('{"decision": "REJECT", "reason": "x"}')
    assert obj == {"decision": "REJECT", "reason": "x"}


def test_extract_strips_thinking():
    obj = extract_json("<thinking>想想</thinking>\n{\"decision\": \"PASS\"}")
    assert obj == {"decision": "PASS"}


def test_extract_fixes_trailing_comma():
    obj = extract_json('{"decision": "REJECT",}')
    assert obj == {"decision": "REJECT"}


def test_extract_none_when_no_json():
    assert extract_json("完全没有 JSON") is None


def test_normalize_decision_reject():
    assert normalize_decision({"decision": "reject"}) == "REJECT"


def test_normalize_decision_none():
    assert normalize_decision(None) is None
