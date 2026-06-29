from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import re

from graphrag_reddit.retrieval.models import QueryFilters


@dataclass(frozen=True)
class ParsedTemporalQuery:
    primary: QueryFilters
    comparison: QueryFilters | None


def _quarter_range(year: int, quarter: int) -> tuple[date, date]:
    if quarter == 1:
        return date(year, 1, 1), date(year, 3, 31)
    if quarter == 2:
        return date(year, 4, 1), date(year, 6, 30)
    if quarter == 3:
        return date(year, 7, 1), date(year, 9, 30)
    return date(year, 10, 1), date(year, 12, 31)


def _subtract_months(anchor: date, months: int) -> date:
    year = anchor.year
    month = anchor.month - months
    while month <= 0:
        year -= 1
        month += 12
    day = min(anchor.day, 28)
    return date(year, month, day)


def parse_temporal_filters(query: str, *, today: date | None = None) -> ParsedTemporalQuery:
    reference_day = today or date.today()
    lowered = query.lower()

    quarter_matches = re.findall(r"\bq([1-4])\s*(20\d{2})\b", lowered)
    if len(quarter_matches) >= 2:
        first_quarter, first_year = quarter_matches[0]
        second_quarter, second_year = quarter_matches[1]
        first_start, first_end = _quarter_range(int(first_year), int(first_quarter))
        second_start, second_end = _quarter_range(int(second_year), int(second_quarter))
        return ParsedTemporalQuery(
            primary=QueryFilters(start_date=first_start, end_date=first_end),
            comparison=QueryFilters(start_date=second_start, end_date=second_end),
        )

    if len(quarter_matches) == 1:
        quarter, year = quarter_matches[0]
        start, end = _quarter_range(int(year), int(quarter))
        return ParsedTemporalQuery(primary=QueryFilters(start_date=start, end_date=end), comparison=None)

    last_months_match = re.search(r"\b(?:last|past)\s+(\d{1,2})\s+months\b", lowered)
    if last_months_match:
        months = int(last_months_match.group(1))
        start = _subtract_months(reference_day, months)
        return ParsedTemporalQuery(primary=QueryFilters(start_date=start, end_date=reference_day), comparison=None)

    if "last quarter" in lowered:
        current_quarter = (reference_day.month - 1) // 3 + 1
        year = reference_day.year
        previous_quarter = current_quarter - 1
        if previous_quarter == 0:
            previous_quarter = 4
            year -= 1
        start, end = _quarter_range(year, previous_quarter)
        return ParsedTemporalQuery(primary=QueryFilters(start_date=start, end_date=end), comparison=None)

    return ParsedTemporalQuery(primary=QueryFilters(), comparison=None)
