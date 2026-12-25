from exdark.data.preprocess.parse_anno_files_classes import (
    parse_exdark_anno_dir_flat,
)
from exdark.data.preprocess.labels_storage import exdark_label2idx


def test_header_only_annotation_produces_empty_processed_file(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()
    output.mkdir()
    (source / "empty.jpg.txt").write_text("% bbGt version=3\n")
    (source / "cat.jpg.txt").write_text(
        "% bbGt version=3\nCat 23 93 810 489 0 0 0 0 0 0 0\n"
    )

    parse_exdark_anno_dir_flat(str(source), str(output), {"cat": "cat"})

    assert (output / "empty.jpg.txt").read_text() == ""
    row = (output / "cat.jpg.txt").read_text().strip()
    assert row.startswith(f"{exdark_label2idx['cat']},23,93,810,489,")
