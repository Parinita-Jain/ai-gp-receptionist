import pytest

from app.services.patient_identity import (
    clean_patient_name,
    normalize_patient_name,
    normalize_indian_phone,
)


# -------------------------
# Patient name tests
# -------------------------

@pytest.mark.parametrize(
    "input_name, expected",
    [
        ("Alex Morgan", "Alex Morgan"),
        ("  Alex Morgan  ", "Alex Morgan"),
        ("Alex    Morgan", "Alex Morgan"),
        ("Alex\tMorgan", "Alex Morgan"),
        ("Alex\nMorgan", "Alex Morgan"),
        ("Ａｌｅｘ Morgan", "Alex Morgan"),
    ],
)
def test_clean_patient_name(input_name, expected):
    assert clean_patient_name(input_name) == expected


@pytest.mark.parametrize(
    "first, second",
    [
        ("Alex Morgan", "alex morgan"),
        (" Alex Morgan ", "ALEX MORGAN"),
        ("Alex    Morgan", "alex morgan"),
    ],
)
def test_normalize_patient_name_matches_equivalent_names(first, second):
    assert normalize_patient_name(first) == normalize_patient_name(second)


@pytest.mark.parametrize(
    "invalid_name",
    [
        "",
        "   ",
        "A",
        "A" * 151,
        None,
        123,
    ],
)
def test_clean_patient_name_rejects_invalid_values(invalid_name):
    with pytest.raises(ValueError):
        clean_patient_name(invalid_name)


# -------------------------
# Indian mobile number tests
# -------------------------

@pytest.mark.parametrize(
    "input_number",
    [
        "9876543210",
        "98765 43210",
        "98765-43210",
        "+91 9876543210",
        "91-9876543210",
        "09876543210",
    ],
)
def test_normalize_indian_phone(input_number):
    assert normalize_indian_phone(input_number) == "9876543210"


@pytest.mark.parametrize(
    "invalid_number",
    [
        "987654321",          # Too short
        "98765432101",        # Too long
        "5876543210",         # Invalid starting digit
        "1234567890",         # Invalid starting digit
        "98765abc10",         # Contains letters
        "Call me at 9876543210",  # Contains arbitrary text
        "9876543210 9876543210",  # Two numbers
        "+1 9876543210",      # Invalid country code
        "",
        "          ",
        None,
        9876543210,
    ],
)
def test_normalize_indian_phone_rejects_invalid_values(invalid_number):
    with pytest.raises(ValueError):
        normalize_indian_phone(invalid_number)