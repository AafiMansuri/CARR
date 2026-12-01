from carr.data.loader import clean_description


def test_strips_template_noise_keeps_content():
    raw = ("## Issue Link / Problem Description\r\n"
           "<!-- Link to related issue -->\r\n"
           "- Fixes #123\r\n\r\n"
           "## Checklist\r\n- [x] Tests added\r\n- [ ] Docs updated\r\n")
    assert clean_description(raw) == "- Fixes #123"


def test_empty_and_none():
    assert clean_description(None) == ""
    assert clean_description("<!-- only a hint -->") == ""


def test_caps_long_descriptions():
    out = clean_description("word " * 500, max_words=400)
    assert out.endswith("[...]") and len(out.split()) == 401
