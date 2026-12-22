"""Exact time primitives. JSON integers are decimal strings; ranges are half-open."""

from __future__ import annotations

import re
from enum import StrEnum
from fractions import Fraction
from math import gcd
from typing import Annotated, Any, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    ValidationInfo,
    WithJsonSchema,
    model_validator,
)

MAX_INTEGER_DIGITS = 128
_INTEGER_LIMIT = 10**MAX_INTEGER_DIGITS
_INT_PATTERN = (
    rf"^(0|-[1-9][0-9]{{0,{MAX_INTEGER_DIGITS - 1}}}|[1-9][0-9]{{0,{MAX_INTEGER_DIGITS - 1}}})$"
)
_NAT_PATTERN = rf"^(0|[1-9][0-9]{{0,{MAX_INTEGER_DIGITS - 1}}})$"
_POS_PATTERN = rf"^[1-9][0-9]{{0,{MAX_INTEGER_DIGITS - 1}}}$"


def _integer(value: Any, info: ValidationInfo) -> int:
    # Python constructors accept integers. A JSON boundary always requires strings.
    if info.mode != "json" and type(value) is int:
        if abs(value) >= _INTEGER_LIMIT:
            raise ValueError("integer exceeds the shared decimal digit limit")
        return value
    if isinstance(value, str) and re.fullmatch(_INT_PATTERN, value):
        return int(value)
    raise ValueError("expected a canonical decimal integer string (or a Python integer)")


def parse_bounded_json_integer(value: Any, info: ValidationInfo) -> int:
    # JSON Schema calls 1.0 an integer. JS parses it identically to 1; agree on
    # this for bounded non-time quantities, while Python construction stays strict.
    if (
        info.mode == "json"
        and type(value) is float
        and value.is_integer()
        and abs(value) <= 9007199254740991
    ):
        return int(value)
    return value


WireInt = Annotated[
    int,
    BeforeValidator(_integer),
    PlainSerializer(str, return_type=str, when_used="json"),
    WithJsonSchema(
        {"type": "string", "pattern": _INT_PATTERN, "maxLength": MAX_INTEGER_DIGITS + 1}
    ),
]
NonNegativeInt = Annotated[
    WireInt,
    Field(ge=0),
    WithJsonSchema({"type": "string", "pattern": _NAT_PATTERN, "maxLength": MAX_INTEGER_DIGITS}),
]
PositiveInt = Annotated[
    WireInt,
    Field(gt=0),
    WithJsonSchema({"type": "string", "pattern": _POS_PATTERN, "maxLength": MAX_INTEGER_DIGITS}),
]


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class Rational(ContractModel):
    """Reduced exact seconds/rate. Wire form rejects noncanonical equivalent fractions."""

    model_config = ConfigDict(json_schema_extra={"x-reduced-rational": True})
    num: WireInt
    den: PositiveInt

    @model_validator(mode="after")
    def reduce(self, info: ValidationInfo) -> Self:
        divisor = gcd(self.num, self.den)
        if divisor != 1:
            if info.mode == "json":
                raise ValueError("wire rational must already be reduced")
            object.__setattr__(self, "num", self.num // divisor)
            object.__setattr__(self, "den", self.den // divisor)
        return self

    @property
    def fraction(self) -> Fraction:
        return Fraction(self.num, self.den)

    @classmethod
    def from_fraction(cls, value: Fraction) -> Self:
        if not isinstance(value, Fraction):
            raise TypeError("use Fraction, not float, for exact time")
        return cls(num=value.numerator, den=value.denominator)

    @classmethod
    def from_decimal(cls, value: str) -> Self:
        """Parse an explicit finite decimal text exactly, including decimal exponents."""
        if not isinstance(value, str) or not re.fullmatch(
            r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value
        ):
            raise ValueError("expected finite decimal text")
        # Bound input/exponent before constructing potentially enormous integers.
        if len(value) > 128 or (
            "e" in value.lower() and abs(int(value.lower().split("e")[1])) > 128
        ):
            raise ValueError("decimal time exceeds parser bounds")
        return cls.from_fraction(Fraction(value))


class NonNegativeRational(Rational):
    num: NonNegativeInt


class PositiveRational(Rational):
    num: PositiveInt


# These names distinguish units at API boundaries without introducing another time authority.
RationalTime = Rational
FrameRate = PositiveRational
TimeBase = PositiveRational


class RoundingMode(StrEnum):
    EXACT = "exact"
    FLOOR = "floor"
    CEIL = "ceil"
    TOWARD_ZERO = "toward_zero"
    NEAREST_EVEN = "nearest_even"


def round_fraction(value: Fraction, mode: RoundingMode) -> int:
    if not isinstance(value, Fraction) or not isinstance(mode, RoundingMode):
        raise TypeError("rounding requires Fraction and explicit RoundingMode")
    if mode is RoundingMode.EXACT:
        if value.denominator != 1:
            raise ValueError("time does not lie on the requested boundary")
        return value.numerator
    if mode is RoundingMode.FLOOR:
        return value.numerator // value.denominator
    if mode is RoundingMode.CEIL:
        return -(-value.numerator // value.denominator)
    if mode is RoundingMode.TOWARD_ZERO:
        return int(value)
    return round(value)  # Fraction implements exact nearest, ties to even.


def _index(value: int, *, negative: bool = False) -> int:
    if type(value) is not int or (not negative and value < 0):
        raise ValueError(
            "expected integer index" if negative else "expected nonnegative integer index"
        )
    return value


def _positive_rate(value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("sample rate must be a positive integer")
    return value


def frame_to_time(frame: int, fps: FrameRate) -> RationalTime:
    return RationalTime.from_fraction(Fraction(_index(frame), 1) / fps.fraction)


def time_to_frame(time: RationalTime, fps: FrameRate, *, rounding: RoundingMode) -> int:
    if time.num < 0:
        raise ValueError("timeline time must be nonnegative")
    return round_fraction(time.fraction * fps.fraction, rounding)


def sample_to_time(sample: int, sample_rate: int) -> RationalTime:
    return RationalTime.from_fraction(Fraction(_index(sample), _positive_rate(sample_rate)))


def time_to_sample(time: RationalTime, sample_rate: int, *, rounding: RoundingMode) -> int:
    if time.num < 0:
        raise ValueError("timeline time must be nonnegative")
    return round_fraction(time.fraction * _positive_rate(sample_rate), rounding)


def pts_to_time(pts: int, time_base: TimeBase) -> RationalTime:
    """Source PTS may be negative and retains its source clock origin."""
    return RationalTime.from_fraction(_index(pts, negative=True) * time_base.fraction)


class FrameRange(ContractModel):
    model_config = ConfigDict(json_schema_extra={"x-ordered-range": True})
    start: NonNegativeInt
    end: NonNegativeInt

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.end < self.start:
            raise ValueError("half-open range end must be >= start")
        return self

    @property
    def count(self) -> int:
        return self.end - self.start

    def contains(self, frame: int) -> bool:
        return self.start <= _index(frame) < self.end


class SampleRange(FrameRange):
    """Half-open sample range; empty intervals are valid domain values."""


class TimeRange(ContractModel):
    model_config = ConfigDict(json_schema_extra={"x-ordered-time-range": True})
    start: NonNegativeRational
    end: NonNegativeRational

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.end.fraction < self.start.fraction:
            raise ValueError("half-open time range end must be >= start")
        return self


class SourceTimestamp(ContractModel):
    """An original PTS, not a rounded timeline frame. Future VFR maps retain these."""

    pts: WireInt
    time_base: TimeBase
    source_frame_index: NonNegativeInt | None = None

    @property
    def time(self) -> RationalTime:
        return pts_to_time(self.pts, self.time_base)
