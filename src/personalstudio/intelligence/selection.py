"""Select bounded review evidence on the decoded presentation clock."""

from bisect import bisect_left, bisect_right
from fractions import Fraction

from personalstudio.core.timebase import Rational

from .models import AnalysisError, fraction


def request_time(value):
    if isinstance(value, Fraction) or type(value) is int:
        return Fraction(value)
    if not isinstance(value, str) or len(value) > 128:
        raise AnalysisError("ANALYSIS_INPUT_INVALID", "Use bounded decimal or fraction text")
    if "/" not in value:
        return Rational.from_decimal(value).fraction
    numerator, denominator = value.split("/")
    if not numerator.isdecimal() or not denominator.isdecimal() or int(denominator) == 0:
        raise AnalysisError(
            "ANALYSIS_INPUT_INVALID", "Use a nonnegative fraction with positive denominator"
        )
    return Fraction(int(numerator), int(denominator))


def samples(rows, cuts, recipe, motion):
    """Keep start, middle, end, shot representatives and a detailed motion window."""
    times = [fraction(row["time"]) for row in rows]
    indices = [row["index"] for row in rows]
    positions = {n: i for i, n in enumerate(indices)}
    boundaries = sorted({positions[c["index"]] for c in cuts if c["index"] in positions})
    selected = set()
    budget = recipe.max_images

    def add(pos):
        if 0 <= pos < len(rows) and len(selected) < budget:
            selected.add(indices[pos])

    for pos in (0, len(rows) - 1, bisect_left(times, (times[0] + times[-1]) / 2)):
        add(pos)
    window = []
    if recipe.profile == "deep":
        reliable = [pair for pair in motion if pair["status"] == "ESTIMATED"]
        center = (
            positions[max(reliable, key=lambda x: x["magnitude_normalized_per_second"])["to"]]
            if reliable
            else boundaries[0]
            if boundaries
            else len(rows) // 2
        )
        size = min(budget - len(selected), 12, len(rows))
        start = min(max(center - size // 2, 0), len(rows) - size)
        for pos in range(start, start + size):
            add(pos)
            window.append(indices[pos])
    if recipe.profile != "quick":
        starts = sorted({0, *boundaries})
        for left, right in zip(starts, [*starts[1:], len(rows)], strict=True):
            add(bisect_left(times, (times[left] + times[right - 1]) / 2, left, right))
    for pos in boundaries:
        for offset in (-1, 0, 1):
            add(pos + offset)
    total = min(budget, 12, len(rows))
    for n in range(total):
        add(bisect_left(times, times[0] + (times[-1] - times[0]) * n / max(1, total - 1)))
    return {
        indices[pos]: 1 + bisect_right(boundaries, pos)
        for pos in range(len(rows))
        if indices[pos] in selected
    }, window
