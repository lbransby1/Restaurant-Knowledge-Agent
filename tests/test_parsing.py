from culinary_kb.ingestion.parsing import assign_item_id, split_restaurant_paragraphs

SAMPLE = """### The Culinary Map of California

**The Gilded Artichoke** is an upscale bistro. Price range: $$$$

Down in **Santa Monica**, **Mar de Cortez** serves tacos. Price range: $
"""


def test_title_is_dropped_and_paragraphs_kept():
    paragraphs = split_restaurant_paragraphs(SAMPLE)
    assert len(paragraphs) == 2
    assert paragraphs[0].startswith("**The Gilded Artichoke**")
    assert paragraphs[1].startswith("Down in **Santa Monica**")


def test_blank_and_whitespace_blocks_ignored():
    text = "### Title\n\n\n\n   \n\nOne restaurant.\n\n"
    assert split_restaurant_paragraphs(text) == ["One restaurant."]


def test_item_ids_start_at_lab_offset():
    assert assign_item_id(0) == 1_000_001
    assert assign_item_id(49) == 1_000_050
