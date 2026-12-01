from __future__ import annotations

import unicodedata

import pytest

from lankadocs.core import (
    PageRecord,
    chunk_page,
    detect_language,
    looks_usable,
    normalize_text,
)


def test_normalize_text_preserves_sinhala_zwj_and_nfc() -> None:
    raw = 'ශ්\u200dරී   ලංකා\r\n\r\n\r\nஇலங்கை\t\te\u0301'
    normalized = normalize_text(raw)
    assert 'ශ්\u200dරී ලංකා' in normalized
    assert '\n\n' in normalized
    assert '\n\n\n' not in normalized
    assert '\r' not in normalized
    assert unicodedata.is_normalized('NFC', normalized)
    assert 'é' in normalized


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        ('ශ්‍රී ලංකා ප්‍රජාතාන්ත්‍රික සමාජවාදී ජනරජය', 'si'),
        ('இலங்கை சனநாயக சோசலிசக் குடியரசு', 'ta'),
        ('Democratic Socialist Republic of Sri Lanka', 'en'),
        ('ශ්‍රී ලංකා Democratic Socialist Republic', 'mixed'),
        ('1234567890 --- !!!', 'und'),
        ('', 'und'),
    ],
)
def test_detect_language(text: str, expected: str) -> None:
    assert detect_language(text) == expected


def test_looks_usable_accepts_sinhala_and_tamil_with_combining_marks() -> None:
    sinhala = 'ශ්‍රී ලංකා ප්‍රජාතාන්ත්‍රික සමාජවාදී ජනරජයේ ගැසට් පත්‍රය ප්‍රකාශයට පත් කරන ලදී.'
    tamil = 'இலங்கை சனநாயக சோசலிசக் குடியரசின் வர்த்தமானி அறிவித்தல் வெளியிடப்பட்டது.'
    assert looks_usable(sinhala)
    assert looks_usable(tamil)


def test_looks_usable_rejects_short_noise_and_mark_only_strings() -> None:
    assert not looks_usable('short text')
    assert not looks_usable('@#$%^&*~^%$#@!*&^%$#@!*&^%$#@!*&^%$#@!*&^%$#@!')
    assert not looks_usable('\u0dca' * 50)


def test_chunk_page_empty_and_validation() -> None:
    empty_page = PageRecord('doc-1', 1, '   \n ', 'native', 'und', 'doc.pdf')
    assert chunk_page(empty_page) == []

    with pytest.raises(ValueError, match='target must exceed overlap'):
        chunk_page(empty_page, target=100, overlap=100)

    with pytest.raises(ValueError, match='non-negative'):
        chunk_page(empty_page, target=100, overlap=-1)


def test_chunk_page_splits_with_overlap_and_deterministic_ids() -> None:
    text = ' '.join(f'sentence_{idx}.' for idx in range(120))
    page = PageRecord('doc-1', 2, text, 'native', 'en', 'doc.pdf', native_character_count=len(text))

    first = chunk_page(page, target=220, overlap=40, minimum=30)
    second = chunk_page(page, target=220, overlap=40, minimum=30)

    assert len(first) > 1
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert all(c.page_number == 2 and c.document_id == 'doc-1' for c in first)
    for prev, curr in zip(first, first[1:], strict=False):
        assert curr.start_character < prev.end_character


def test_chunk_page_does_not_split_sinhala_combining_marks_or_drop_tail() -> None:
    word = 'ක්\u200dරියාත්මක '
    text = (word * 40).strip()
    page = PageRecord('doc-si', 1, text, 'native', 'si', 'si.pdf', native_character_count=len(text))

    chunks = chunk_page(page, target=120, overlap=25, minimum=20)
    assert len(chunks) > 1
    for chunk in chunks:
        assert not unicodedata.category(chunk.text[0]).startswith('M')
        assert chunk.text[0] not in ('\u200c', '\u200d')

    no_overlap_chunks = chunk_page(page, target=200, overlap=0, minimum=80)
    assert no_overlap_chunks[-1].end_character == len(text)
