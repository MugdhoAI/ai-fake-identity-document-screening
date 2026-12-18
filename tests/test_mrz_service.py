from backend.services.mrz_service import parse_mrz

TD3 = (
    "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<\n"
    "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
)


def test_td3_sample_parses_and_checks_pass():
    result = parse_mrz(TD3)
    assert result["detected"] is True
    assert result["format"] == "TD3"
    assert result["fields"]["document_number"] == "L898902C3"
    assert result["fields"]["date_of_birth"] == "740812"
    assert result["fields"]["expiry_date"] == "120415"
    assert result["status"] == "PASS"
    assert all(check["status"] == "PASS" for check in result["checks"])

TD2 = (
"I<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<\n"
"D231458907UTO7408122F1204159<<<<<<<6"
)

TD1 = (
"I<UTOD231458907<<<<<<<<<<<<<<<\n"
"7408122F1204159UTO<<<<<<<<<<<6\n"
"ERIKSSON<<ANNA<MARIA<<<<<<<<<<"
)


def test_td2_sample_parses_and_checks_pass():
    result = parse_mrz(TD2)
    assert result["detected"] is True
    assert result["format"] == "TD2"
    assert result["fields"]["document_number"] == "D23145890"
    assert result["status"] == "PASS"
    assert all(check["status"] == "PASS" for check in result["checks"])


def test_td1_sample_parses_and_checks_pass():
    result = parse_mrz(TD1)
    assert result["detected"] is True
    assert result["format"] == "TD1"
    assert result["fields"]["document_number"] == "D23145890"
    assert result["fields"]["date_of_birth"] == "740812"
    assert result["status"] == "PASS"
    assert all(check["status"] == "PASS" for check in result["checks"])


def test_altered_digit_fails_matching_check_with_warning():
    altered = TD3.replace("740812", "740813")
    result = parse_mrz(altered)
    assert result["detected"] is True
    assert result["status"] == "WARNING"
    failed = [c["name"] for c in result["checks"] if c["status"] == "WARNING"]
    assert "date_of_birth" in failed
    assert "composite" in failed
    assert "document_number" not in failed


def test_text_without_mrz_reports_not_detected():
    result = parse_mrz("Name: Ada Lovelace\nDocument ID: SPEC-2024-001")
    assert result["detected"] is False
    assert result["format"] is None
    assert result["status"] == "NOT_DETECTED"


def test_mrz_found_inside_ocr_text():
    text = "PASSPORT\n" + TD3 + "\nIssued by Utopia"
    result = parse_mrz(text)
    assert result["detected"] is True
    assert result["format"] == "TD3"    

from backend.services.validation import validate


def test_validation_cross_checks_mrz_against_visual_fields():
    ocr = {
        "status": "ok",
        "fields": {
            "name": {"value": "Anna Maria Eriksson"},
            "dob": {"value": "1974-08-13"},
            "id_number": {"value": "L898902C3"},
            "expiry_date": {"value": "2012-04-15"},
        },
        "mrz": parse_mrz(TD3),
    }
    result = validate(ocr)
    rules = {check["rule"]: check["status"] for check in result["checks"]}
    assert rules["MRZ check digits"] == "PASS"
    assert rules["MRZ document number matches visual field"] == "PASS"
    assert rules["MRZ date of birth matches visual field"] == "WARNING"
    assert rules["MRZ expiry date matches visual field"] == "PASS"
    assert result["status"] == "WARNING"    