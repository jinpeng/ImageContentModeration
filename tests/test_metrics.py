from scripts.lib.metrics import compute_metrics


def test_perfect():
    m = compute_metrics(["REJECT", "PASS"], ["REJECT", "PASS"])
    assert m["recall"] == 1.0
    assert m["fpr"] == 0.0
    assert m["accuracy"] == 1.0
    assert m["f1"] == 1.0


def test_hand_computed():
    # pred:  R  P  R  P
    # true:  R  R  P  P
    # tp=1, fn=1, fp=1, tn=1 → recall=0.5, fpr=0.5, precision=0.5
    m = compute_metrics(["REJECT", "PASS", "REJECT", "PASS"],
                        ["REJECT", "REJECT", "PASS", "PASS"])
    assert m["tp"] == 1 and m["fn"] == 1 and m["fp"] == 1 and m["tn"] == 1
    assert m["recall"] == 0.5
    assert m["fpr"] == 0.5
    assert m["precision"] == 0.5


def test_no_positive_true_avoids_div_zero():
    m = compute_metrics(["PASS", "PASS"], ["PASS", "PASS"])
    assert m["recall"] == 0.0
    assert m["fpr"] == 0.0
