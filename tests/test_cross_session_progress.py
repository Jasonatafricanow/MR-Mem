"""Cross-session state changes must end in dated, attributable user evidence."""

import pytest

from mr_mem_aml import moves


@pytest.mark.parametrize("scene", ["chat", "work"])
def test_after_and_settles_share_original_json_numbering(scene):
    rows = [
        ("M2", "old B", {}),
        ("M8", "dropped", {}),
        ("M1", "old A", {}),
        ("M3", "B postponed", {"after": ["b1", "b2"], "settles": ["b1", "N1", "N4"]}),
    ]
    invalid = []
    if scene == "chat":
        parsed = moves.parse_step1_chat(
            [dict(turns=m, text=t, **links) for m, t, links in rows],
            ["user"] * 3, n_steps=1, invalid=invalid,
        )
    else:
        parsed = moves.parse_step1(
            {"moves": [dict(msg=m, move=t, **links) for m, t, links in rows]},
            ["user"] * 3, n_steps=1, invalid=invalid,
        )
    assert parsed[-1]["after"] == ["b2"]
    assert parsed[-1]["settles"] == ["b2", "N1"]
    assert set(invalid) == {"b2", "N4"}


def test_stopping_a_window_drops_and_remaps_both_kinds_of_refs():
    blocks = [{"sources": [4]}, {"sources": [0]},
              {"sources": [1], "after": ["b1", "b2"], "settles": ["b1", "b2", "N1"]}]
    last = moves.compiled_before(blocks, 2)[-1]
    assert last["after"] == ["b1"]
    assert last["settles"] == ["b1", "N1"]
