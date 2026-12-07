import pytest
from pydantic import ValidationError

from culinary_kb.schemas import Restaurant

BASE = {
    "name": "The Gilded Artichoke",
    "location": "Silver Lake",
    "type": "upscale bistro",
    "food_style": "Farm-to-Table Californian",
    "environment": "a high-end greenhouse feel.",
}


def test_optional_fields_default_sensibly():
    r = Restaurant(**BASE)
    assert r.rating is None
    assert r.signatures == []
    assert r.shortcomings == []


@pytest.mark.parametrize("field,value", [("rating", 5.1), ("rating", -1), ("price_range", 0), ("price_range", 5)])
def test_out_of_range_values_rejected(field, value):
    with pytest.raises(ValidationError):
        Restaurant(**BASE, **{field: value})
