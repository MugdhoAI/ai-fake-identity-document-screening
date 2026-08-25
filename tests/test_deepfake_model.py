from backend.services.deepfake_model import is_manipulated_label
def test_fake_label_mapping():
    assert is_manipulated_label("FAKE")
    assert is_manipulated_label("AI_GENERATED")
    assert not is_manipulated_label("REAL")
