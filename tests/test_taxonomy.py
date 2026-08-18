from scripts.lib.taxonomy import map_category, map_severity


def test_map_category_known():
    assert map_category("violence") == "血腥暴力"


def test_map_category_case_insensitive():
    assert map_category("VIOLENCE") == "血腥暴力"


def test_map_category_unknown_falls_back():
    assert map_category("weird-thing") == "其他"


def test_map_category_none_falls_back():
    assert map_category(None) == "其他"


def test_map_severity_pass_is_none():
    assert map_severity("血腥暴力", "PASS") == "none"


def test_map_severity_reject_known():
    assert map_severity("血腥暴力", "REJECT") == "高"


def test_map_severity_reject_unknown_defaults_low():
    assert map_severity("其他", "REJECT") == "低"
