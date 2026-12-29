"""Korean number rules for the v011 training targets and diagnostic gates (DEC-20261101-003).

Apply canonical() to both sides of a Korean diagnostic comparison only. It can collapse non-numbers
such as 이번 to 2번. Keep it out of primary FLEURS scoring and subtitle rendering.

style() resolves an annotated (written)/(spoken) pair the usual Korean way: native counts up to
ten stay in Hangul (한 번, 두 명, 둘 다), clock hours and everything else use digits (2시, 10월, 30분),
and spoken 만/억 amounts are grouped by 만 (72만 원). canonical() rewrites both a reference and a
hypothesis so that any spelling of the same number before a counter compares equal.
"""

import re
from decimal import Decimal

UNITS = {
    "한": 1,
    "하나": 1,
    "두": 2,
    "둘": 2,
    "세": 3,
    "셋": 3,
    "네": 4,
    "넷": 4,
    "다섯": 5,
    "여섯": 6,
    "일곱": 7,
    "여덟": 8,
    "아홉": 9,
}
TENS = {
    "열": 10,
    "스물": 20,
    "스무": 20,
    "서른": 30,
    "마흔": 40,
    "쉰": 50,
    "예순": 60,
    "일흔": 70,
    "여든": 80,
    "아흔": 90,
}
SINO = "영공일이삼사오육칠팔구"
SINO_DIGITS = str.maketrans(SINO, "00123456789")
SMALL = {"십": 10, "백": 100, "천": 1000}
BIG = {"만": 10**4, "억": 10**8, "조": 10**12}
COUNTERS = sorted(
    set(
        """
원 명 분 개 번 배 대 초 시 시간 살 세 월 일 년 주 주일 주년 개월 달 층 차 차로 장 권 잔 마리 병 벌 켤레 송이
그루 군데 곳 가지 등 위 점 회 호 호선 호실 퍼센트 프로 킬로 킬로미터 미터 센티 센치 그램 도 박 쪽 통 줄 판
학년 반 인분 사람 가구 채 바퀴 걸음 시즌 단계 부 편 곡 화 교시 학기 년도 일째 달러 엔 위안 유로 박스 팩 세트
""".split()
    ),
    key=len,
    reverse=True,
)
COUNTER = "|".join(COUNTERS)
NATIVE_TENS = "|".join(sorted(TENS, key=len, reverse=True))
NATIVE_UNITS = "|".join(sorted(UNITS, key=len, reverse=True))
# An empty native form would let the counter 일 consume the start of 일억.
NATIVE = rf"(?:(?:{NATIVE_TENS})(?:{NATIVE_UNITS})?|(?:{NATIVE_UNITS}))"
# A chunk can mix digits and units (5천). Only spaces after large units
# split a number into chunks, as in 1억 5천만.
# Consume separators only between digits, keeping sentence punctuation outside.
DIGITS = r"\d+(?:,\d+)*(?:\.\d+)?"
CHUNK = rf"(?:[\d{SINO}{''.join(SMALL)}{''.join(BIG)}]|(?<=\d)[,.](?=\d)|(?<=\d)\s(?=[만억조]))+"
SINO_EXPR = rf"{CHUNK}(?:(?<=[만억조])\s{CHUNK})*"
NUMBER = re.compile(rf"(?<![가-힣\d.])({NATIVE}|{SINO_EXPR})\s?({COUNTER})")
STANDALONE = re.compile(r"(?<![가-힣\d])(하나|둘|셋|넷)(?![가-힣])")
DIGIT_TAIL = r"(?:[\d십백천만억조]|(?<=\d)[,.](?=\d))*"
DIGIT_BIG = re.compile(
    rf"(?<![\d,.])({DIGITS}\s?[만억조]{DIGIT_TAIL}(?:\s\d{DIGIT_TAIL})*)"
)
COEFFICIENT = re.compile(DIGITS)


def native_value(word):
    m = re.fullmatch(rf"({'|'.join(TENS)})?({'|'.join(UNITS)})?", word)
    if not word or not m:
        return None
    return TENS.get(m.group(1) or "", 0) + UNITS.get(m.group(2) or "", 0)


def sino_value(expr):
    """Value of digits and Sino-Korean numerals mixed, e.g. 칠십이만, 2만 5000, 1억 5천만; None if not a number."""
    # Read adjacent digits as a single coefficient, including mixed forms like 1이3.
    expr = "".join(expr.split()).translate(SINO_DIGITS)
    total = section = 0
    num, i = None, 0
    while i < len(expr):
        c = expr[i]
        if match := COEFFICIENT.match(expr, i):
            digits = match.group().replace(",", "")
            num = Decimal(digits) if "." in digits else int(digits)
            i = match.end()
            continue
        if c in SMALL:
            section += (1 if num is None else num) * SMALL[c]
            num = None
        elif c in BIG:
            # A bare 만 implies one unit, whereas 0.0만 explicitly means zero.
            coefficient = 1 if num is None and not section else section + (num or 0)
            total += coefficient * BIG[c]
            section, num = 0, None
        else:
            return None
        i += 1
    return total + section + (num or 0)


def value(expr):
    native = native_value(expr)
    return native if native is not None else sino_value(expr)


def canonical(text):
    """Every number written before a counter, in digits or Hangul, as digits: 두 명 = 2명, 만 원 = 1만 원 = 10,000원."""
    text = text.replace("시월", "10월").replace("유월", "6월")

    def normalize(match):
        suffix = match[2] if match.lastindex == 2 else ""
        # Keep leading zeros in identifiers such as 영일공 호 (010호).
        digits = match[1].translate(SINO_DIGITS)
        if digits.isdecimal():
            return digits + suffix
        parsed = value(match[1])
        if parsed is None:
            return match[0]
        if isinstance(parsed, Decimal):
            return format(parsed.normalize(), "f") + suffix
        return str(parsed) + suffix

    text = NUMBER.sub(normalize, text)
    text = DIGIT_BIG.sub(normalize, text)
    text = STANDALONE.sub(lambda m: str(UNITS[m.group(1)]), text)
    return re.sub(r"(?<=\d),(?=\d{3})", "", text)


def grouped(n):
    """72만, 2만 5000, 1억 5000만: Korean grouping by 만."""
    parts = [(n // 10**8, "억"), (n // 10**4 % 10**4, "만"), (n % 10**4, "")]
    return " ".join(f"{v}{u}" for v, u in parts if v)


def style(written, spoken):
    """The target text for one annotated (written)/(spoken) pair."""
    written, spoken = written.strip(), spoken.strip()
    m = re.match(rf"({NATIVE})(?:\s?({COUNTER}))?", spoken)
    if (
        m
        and m.group(1)
        and m.group(2) != "시"
        and (native_value(m.group(1)) or 99) <= 10
        and (m.group(2) or not spoken[m.end() :].strip())
    ):
        return spoken
    d = re.match(r"(\d[\d,]*)(.*)", written)
    if d and re.search("[만억]", spoken) and int(d.group(1).replace(",", "")) >= 10**4:
        number, rest = grouped(int(d.group(1).replace(",", ""))), d.group(2)
        # 72만 원 but 2만 5000원: a counter after a Hangul unit is spaced, after a digit it is not.
        return number + (
            " " + rest.lstrip()
            if number[-1] in "만억" and re.match(r"\s?[가-힣]", rest)
            else rest.lstrip()
        )
    return written
