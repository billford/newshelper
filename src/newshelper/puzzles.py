"""Spots daily puzzle-hint pages ("Today's Wordle Hints for December 9").

Publishers post one every day and they rank in the feeds, but they aren't
news. Titles only, and deliberately narrow: a puzzle name and a word like
"hints" must both appear, so a story *about* Wordle still gets through.
"""

import re

_HELP = r"(?:hints?|answers?|clues?|solutions?)"
# Names that mean a puzzle wherever they appear.
_NAMES = r"(?:wordle|quordle|octordle|crossword|sudoku|spelling bee)"
# Ordinary words that are also puzzles: only when right next to the help word.
_AMBIGUOUS = r"(?:connections|strands|pips)"

_PUZZLE_HINTS = re.compile(
    rf"\b{_NAMES}\b.*\b{_HELP}\b"
    rf"|\b{_HELP}\b.*\b{_NAMES}\b"
    rf"|\b{_AMBIGUOUS}(?: sports edition)? (?:today )?{_HELP}\b"
    rf"|\b{_HELP} (?:for|to) (?:today['’]s )?(?:nyt )?{_AMBIGUOUS}\b",
    re.IGNORECASE,
)


def is_puzzle_hints(title: str) -> bool:
    """True if the headline is a daily puzzle-hint page."""
    return _PUZZLE_HINTS.search(title) is not None
