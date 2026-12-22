"""Turning FPL's short news text into numbers (for the statistical model) or into anonymous text (for the LLM)."""
import re
from datetime import date, datetime
from typing import Optional

BACK = re.compile(r"(?:expected back|suspended until)\s+(\d{1,2}) ([A-Z][a-z]{2})", re.IGNORECASE)
MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
MOVED = re.compile(r"\b(loan|loaned|joined|transferred|signed|moved|sold)\b", re.IGNORECASE)
LONGEST_ABSENCE = 330  # days; a date further ahead than this is really one that has just passed


def days_until_back(news: str, today: date) -> Optional[int]:
    """Days until the return date in the news; 0 if it has passed; None if there isn't one. News gives no year."""
    found = BACK.search(news or "")
    if not found or found[2].lower() not in MONTHS:
        return None
    try:
        back = date(today.year, MONTHS[found[2].lower()], int(found[1]))
    except ValueError:
        return None
    if back < today:
        back = date(today.year + 1, back.month, min(back.day, 28) if back.month == 2 else back.day)
    days = (back - today).days
    return days if days <= LONGEST_ABSENCE else 0


def anonymous(news: str) -> str:
    """News that names a new club would identify the player, so transfers become a generic phrase."""
    if MOVED.search(news or ""):
        return "Out on loan at another club" if "loan" in news.lower() else "Has left for another club"
    return news or ""


def day_of(deadline: str) -> date:
    return datetime.fromisoformat(deadline).date()
