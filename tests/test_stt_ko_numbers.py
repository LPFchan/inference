"""Original v011 examples for DEC-20261101-003."""

import re

from training.qwen_asr.ko_numbers import canonical, style


def test_annotated_target_style():
    pairs = [
        (("3개", "세 개"), "세 개"),
        (("2시", "두 시"), "2시"),
        (("10월", "시 월"), "10월"),
        (("30분", "삼십 분"), "30분"),
        (("720,000원", "칠십이만 원"), "72만 원"),
        (("1", "원"), "1"),
        (("2", "둘"), "둘"),
        (("12명", "열두 명"), "12명"),
        (("20살", "스무 살"), "20살"),
        (("10,000원", "만 원"), "1만 원"),
        (("25,000원", "이만 오천 원"), "2만 5000원"),
        (("1번", "한 번"), "한 번"),
        (("아니고요.", "아니구요."), "아니고요."),
    ]
    for (w, s), want in pairs:
        assert style(w, s) == want, (w, s, style(w, s), want)


def test_equivalent_counter_spellings():
    same = [
        ("두 명", "2명"),
        ("십대", "10대"),
        ("만 원", "1만 원"),
        ("만 원", "10,000원"),
        ("두 배", "2배"),
        ("한 번 더", "1번 더"),
        ("오 분 후에", "5분 후에"),
        ("시월 육일", "10월 6일"),
        ("72만 원", "720,000원"),
        ("2만 5000원", "이만 오천 원"),
        ("둘 다", "2 다"),
        ("세 시", "3시"),
        ("스물다섯 살", "25살"),
        ("천오백 원", "1,500원"),
    ]
    for a, b in same:
        assert canonical(a).replace(" ", "") == canonical(b).replace(" ", ""), (
            a,
            b,
            canonical(a),
            canonical(b),
        )


def test_sino_one_and_mixed_amounts():
    for text, expected in [
        ("일 분", "1분"),
        ("일 년", "1년"),
        ("일 원", "1원"),
        ("일억 원", "100000000원"),
        ("2만 5천원", "25000원"),
        ("2만5천 원", "25000원"),
        ("1억 5천만 원", "150000000원"),
        ("삼천200원", "3200원"),
        ("1억 5천만", "150000000"),
        ("1억 5천만, 그리고", "150000000, 그리고"),
    ]:
        assert canonical(text) == expected


def test_digit_readings_preserve_the_entire_identifier():
    bus = canonical("이공이 번 버스")
    assert bus == canonical("202번 버스") == canonical("이백이 번 버스")
    assert bus != canonical("이 번 버스")
    assert canonical("일이삼사 번") == "1234번"
    assert canonical("영일공 호") == canonical("010호") == "010호"
    assert canonical("영일공 호") != canonical("10호")
    assert canonical("1이3 번") == "123번"
    assert canonical("이공이만 원") == "2020000원"
    assert canonical("일곱 명") == "7명"


def test_decimal_amounts_are_consumed_as_a_whole():
    for text, expected in [
        ("1.5만 원", "15000원"),
        ("1.5 만 원", "15000원"),
        ("0.05억", "5000000"),
        ("1억 2.5만 원", "100025000원"),
        ("1.5만 2천원", "17000원"),
        ("1.5천 원, 2명", "1500원, 2명"),
        ("1.00001만 원", "10000.1원"),
        ("0.0만 원", "0원"),
        ("3.14초", "3.14초"),
        ("1,234.5만 원", "12345000원"),
        (".5만 원", ".5만 원"),
        ("1.5만 원. 2만 원", "15000원. 20000원"),
    ]:
        assert canonical(text) == expected
    assert canonical("1.5만 원") == canonical("1만 5000원")


def test_ordinary_words():
    for text in [
        "한국 사람",
        "네 알겠습니다",
        "이게 요즘",
        "일요일에",
        "그 사람은 이사를 갔다",
    ]:
        assert not re.search(r"\d", canonical(text)), (text, canonical(text))
