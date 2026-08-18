from scripts.eval import build_true_decision, align_predictions


def test_build_true_decision():
    import json
    from scripts.lib.prompts import build_assistant_content
    item = {"messages": [
        {"role": "user", "content": "<image>..."},
        {"role": "assistant", "content": build_assistant_content("REJECT", "血腥暴力", "高", "x")},
    ]}
    assert build_true_decision(item) == "REJECT"


def test_align_predictions():
    # 预测数 != 真值数时抛错，防错位
    try:
        align_predictions([1, 2], [1, 2, 3])
        assert False, "should raise"
    except AssertionError:
        pass
