"""
Tests for dynamic option expiry selection logic in KiteFetcher.

Verifies:
  - Before expiry -> correct monthly contract selected
  - On expiry day -> still valid (>= today check)
  - After expiry -> automatically selects next monthly expiry
  - No expired contract is ever selected
  - Monthly detection heuristic (last-in-month) works correctly
"""

import sys
import os
from datetime import date, timedelta

# Ensure project root is on sys.path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.kite_fetcher import KiteFetcher


# ── Helper to build synthetic expiry lists ──────────────────────────────

def _weekly_expiries(year: int, month: int, weeks: int = 4) -> list[date]:
    """Generate synthetic weekly Thursday expiries for a month."""
    import calendar
    cal = calendar.Calendar()
    thursdays = [
        d for d in cal.itermonthdates(year, month)
        if d.month == month and d.weekday() == 3  # Thursday
    ]
    return thursdays[:weeks]


def _build_expiry_list() -> list[date]:
    """Build a realistic multi-month expiry list (Jun-Sep 2026)."""
    expiries: list[date] = []
    for m in range(6, 10):  # Jun, Jul, Aug, Sep
        expiries.extend(_weekly_expiries(2026, m))
    return sorted(expiries)


EXPIRIES = _build_expiry_list()


# ── Tests ────────────────────────────────────────────────────────────────

class TestSelectMonthlyExpiry:
    """Tests for KiteFetcher._select_monthly_expiry()."""

    def test_selects_monthly_not_weekly(self):
        """Should select the last expiry (monthly) of the nearest valid month."""
        # Simulate today = July 1, 2026
        today = date(2026, 7, 1)
        result = KiteFetcher._select_monthly_expiry(EXPIRIES, today)

        # The monthly expiry for July should be the LAST Thursday of July
        july_expiries = [e for e in EXPIRIES if e.month == 7 and e >= today]
        expected_monthly = max(july_expiries)  # Last Thursday = monthly

        assert result == expected_monthly, (
            f"Expected monthly {expected_monthly}, got {result}"
        )

    def test_never_returns_expired(self):
        """No expired contract should ever be selected."""
        today = date(2026, 7, 5)
        result = KiteFetcher._select_monthly_expiry(EXPIRIES, today)

        assert result is not None
        assert result >= today, f"Returned expired date {result} (today={today})"

    def test_after_june_expiry_skips_june(self):
        """After all June expiries pass, June contracts must never be selected."""
        june_expiries = [e for e in EXPIRIES if e.month == 6]
        # Set today to day after last June expiry
        today = max(june_expiries) + timedelta(days=1)
        result = KiteFetcher._select_monthly_expiry(EXPIRIES, today)

        assert result is not None
        assert result.month != 6, f"Selected expired June date {result}"
        assert result >= today

    def test_on_expiry_day_still_valid(self):
        """On the expiry day itself, the contract should still be valid."""
        july_expiries = [e for e in EXPIRIES if e.month == 7]
        monthly_expiry = max(july_expiries)

        # Set today = expiry day
        result = KiteFetcher._select_monthly_expiry(EXPIRIES, today=monthly_expiry)
        assert result is not None
        assert result >= monthly_expiry

    def test_all_expired_returns_none(self):
        """If every expiry is in the past, return None."""
        future_today = date(2027, 1, 1)
        result = KiteFetcher._select_monthly_expiry(EXPIRIES, today=future_today)
        assert result is None

    def test_empty_list_returns_none(self):
        """Empty expiry list should return None."""
        result = KiteFetcher._select_monthly_expiry([], today=date(2026, 7, 1))
        assert result is None

    def test_single_expiry_treated_as_monthly(self):
        """A single valid expiry should be selected (it's the only one in its month)."""
        single = [date(2026, 8, 15)]
        result = KiteFetcher._select_monthly_expiry(single, today=date(2026, 8, 1))
        assert result == date(2026, 8, 15)

    def test_auto_rollover_across_months(self):
        """After July monthly expires, should auto-select August monthly."""
        july_expiries = [e for e in EXPIRIES if e.month == 7]
        aug_expiries = [e for e in EXPIRIES if e.month == 8]

        # Day after July monthly expiry
        today = max(july_expiries) + timedelta(days=1)
        result = KiteFetcher._select_monthly_expiry(EXPIRIES, today)

        expected = max(aug_expiries)  # August monthly
        assert result == expected, f"Expected {expected}, got {result}"

    def test_monthly_is_last_in_month(self):
        """The monthly expiry should be the last expiry date within its month."""
        today = date(2026, 7, 1)
        result = KiteFetcher._select_monthly_expiry(EXPIRIES, today)

        # Verify it's actually the last expiry in that month
        same_month = [e for e in EXPIRIES if e.month == result.month and e.year == result.year and e >= today]
        assert result == max(same_month), (
            f"Selected {result} but last-in-month is {max(same_month)}"
        )


class TestToDate:
    """Tests for KiteFetcher._to_date() coercion helper."""

    def test_date_passthrough(self):
        d = date(2026, 7, 1)
        assert KiteFetcher._to_date(d) == d

    def test_datetime_to_date(self):
        from datetime import datetime
        dt = datetime(2026, 7, 1, 14, 30, 0)
        assert KiteFetcher._to_date(dt) == date(2026, 7, 1)

    def test_string_to_date(self):
        assert KiteFetcher._to_date("2026-07-01") == date(2026, 7, 1)

    def test_pandas_timestamp(self):
        import pandas as pd
        ts = pd.Timestamp("2026-07-01")
        assert KiteFetcher._to_date(ts) == date(2026, 7, 1)


# ── Run tests ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Running expiry selection tests...\n")
    passed = 0
    failed = 0

    for cls in (TestSelectMonthlyExpiry, TestToDate):
        instance = cls()
        for name in sorted(dir(instance)):
            if not name.startswith("test_"):
                continue
            test_fn = getattr(instance, name)
            try:
                test_fn()
                print(f"  PASS {cls.__name__}.{name}")
                passed += 1
            except AssertionError as e:
                print(f"  FAIL {cls.__name__}.{name}: {e}")
                failed += 1
            except Exception as e:
                print(f"  FAIL {cls.__name__}.{name}: UNEXPECTED ERROR: {e}")
                failed += 1

    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed")
    if failed:
        sys.exit(1)
    else:
        print("All tests passed!")
