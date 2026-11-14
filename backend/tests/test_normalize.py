from app.pipeline.normalize import normalize, normalize_text


def test_homoglyphs_in_russian_words():
    assert normalize_text("Peмонт стаpыx домов ПOД ключ") == "Ремонт старых домов ПОД ключ"


def test_latin_words_untouched():
    assert normalize_text("Отделка White box, Wi-Fi, HOME") == "Отделка White box, Wi-Fi, HOME"


def test_invisible_and_special_spaces():
    assert normalize_text("сан​техника и⁠ электрика️") == "сантехника и электрика"


def test_literal_escapes_and_line_separators():
    assert normalize_text("Штукатурка\\u2028Покраска Обои") == "Штукатурка\nПокраска\nОбои"


def test_emoji_become_spaces():
    assert normalize_text("✅Штукатурка🔹покраска\n➤ обои") == "Штукатурка покраска\nобои"


def test_yo_and_decomposed_letters():
    assert normalize_text("шпаклёвка, ЁЛКА, мой, ламина́т") == "шпаклевка, ЕЛКА, мой, ламинат"


def test_whitespace_squeeze():
    assert normalize_text("  a   b \n\n\n\n c  ") == "a b\n\nc"


def test_offsets_map_back_to_raw():
    raw = "✅ Делаем  cантехнику​ и электрику"
    n = normalize(raw)
    start = n.text.index("сантехнику")
    s, e = n.to_raw(start, start + len("сантехнику"))
    assert raw[s:e] == "cантехнику"  # исходное слово с латинской «c»
    start = n.text.index("электрику")
    s, e = n.to_raw(start, start + len("электрику"))
    assert raw[s:e] == "электрику"
    assert len(n.index) == len(n.text) + 1


def test_empty():
    assert normalize_text("") == ""
    assert normalize_text("   \n ") == ""


def test_single_letter_homoglyph_words():
    assert normalize_text("ремонт c нуля, B Москве; класс B, тип C") == "ремонт с нуля, В Москве; класс B, тип C"
