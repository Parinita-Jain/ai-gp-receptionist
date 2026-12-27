import re
import unicodedata


def clean_patient_name(value: str) -> str:
    """
    Normalise a patient's display name.

    - Apply Unicode normalisation.
    - Remove leading/trailing whitespace.
    - Collapse repeated spaces, tabs and newlines.
    - Preserve the original letter casing.
    """
    if not isinstance(value, str):
        raise ValueError("Patient name must be text.")

    name = unicodedata.normalize("NFKC", value)
    name = " ".join(name.split())

    if not name:
        raise ValueError("Patient name cannot be empty.")

    if len(name) < 2 or len(name) > 150:
        raise ValueError("Patient name must contain between 2 and 150 characters.")

    return name


def normalize_patient_name(value: str) -> str:
    """
    Produce a consistent name for identity matching.

    Case-insensitive, whitespace-normalised matching.
    """
    return clean_patient_name(value).casefold()


def normalize_indian_phone(value: str) -> str:
    """
    Validate and normalise an Indian mobile number.

    Accepted examples:
    9876543210
    98765 43210
    98765-43210
    +91 9876543210
    91-9876543210
    09876543210

    Returns the canonical 10-digit mobile number.
    """
    if not isinstance(value, str):
        raise ValueError("Mobile number must be provided as text.")

    value = value.strip()

    # Only allow digits, spaces, hyphens and an optional leading '+'.
    if not re.fullmatch(r"\+?[\d\s-]+", value):
        raise ValueError("Enter a valid Indian mobile number.")

    digits = re.sub(r"[\s-]", "", value)

    if digits.startswith("+"):
        digits = digits[1:]

    if digits.startswith("91") and len(digits) == 12:
        digits = digits[2:]
    elif digits.startswith("0") and len(digits) == 11:
        digits = digits[1:]

    if not re.fullmatch(r"[6-9]\d{9}", digits):
        raise ValueError("Enter a valid 10-digit Indian mobile number.")

    return digits