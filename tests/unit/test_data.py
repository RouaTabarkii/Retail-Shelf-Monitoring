from src.pipeline.prepare import clean_labels, prepare


def test_clean_labels_filters_and_clips():
    text = "0 0.5 0.5 1.4 0.2\nmauvaise ligne\n0 0.1 0.1 0 0.1"
    assert clean_labels(text) == ["0 0.500000 0.500000 1.000000 0.200000"]


def test_synthetic_dataset_is_reproducible(tmp_path):
    cfg = {"source": "synthetic", "max_train": 3, "max_val": 2, "seed": 1}
    a, b = prepare(cfg, tmp_path / "a"), prepare(cfg, tmp_path / "b")
    assert len(list((a / "images/train").iterdir())) == 3
    assert (a / "labels/val/00000.txt").read_text() == (
        b / "labels/val/00000.txt"
    ).read_text()
