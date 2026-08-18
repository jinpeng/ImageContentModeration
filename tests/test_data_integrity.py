import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def _load(name):
    return json.loads((PROCESSED / name).read_text(encoding="utf-8"))


def test_train_val_exist_and_nonempty():
    for name in ("train.json", "val.json", "eval.json"):
        assert (PROCESSED / name).exists(), name


def test_train_val_no_image_overlap():
    train = _load("train.json")
    val = _load("val.json")
    train_imgs = {it["images"][0] for it in train}
    val_imgs = {it["images"][0] for it in val}
    assert train_imgs.isdisjoint(val_imgs)


def test_all_images_exist_on_disk():
    for name in ("train.json", "val.json", "eval.json"):
        for it in _load(name):
            assert Path(it["images"][0]).exists(), it["images"][0]


def test_every_item_has_valid_assistant_json():
    import scripts.lib.json_parser as jp
    for name in ("train.json", "val.json", "eval.json"):
        for it in _load(name):
            obj = jp.extract_json(it["messages"][1]["content"])
            assert obj is not None
            assert obj["decision"] in ("PASS", "REJECT")
