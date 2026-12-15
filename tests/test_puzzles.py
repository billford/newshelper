"""Tests for the puzzle-hint filter."""

import pytest

from newshelper.models import HeadlineCandidate
from newshelper.puzzles import is_puzzle_hints
from newshelper.rank import top_stories


@pytest.mark.parametrize("title", [
    "Today’s Wordle Hints for December 9, 20206 - The New York Times",
    "NYT Connections hints and answers for Tuesday, December 15",
    "Today's NYT Strands Hints, Answer and Help for Dec. 15 - CNET",
    "Hints for today's Connections",
    "NYT Mini Crossword answers for December 15",
])
def test_puzzle_hint_pages_are_spotted(title):
    assert is_puzzle_hints(title)


@pytest.mark.parametrize("title", [
    "Wordle creator sells game to The New York Times",
    "Haitians demand answers from police after gangs kill 47 - NBC News",
    "Prosecutors hint at plans to retry Lindsay Clancy on murder charges - BBC",
    "Senator faces questions over connections to lobbyist, and answers few",
    "War May Answer Longtime Riddle of Iranian Dams - The New York Times",
])
def test_real_news_is_kept(title):
    assert not is_puzzle_hints(title)


def test_top_stories_gives_the_slot_to_the_next_story():
    candidates = [
        HeadlineCandidate(title=title, link=f"https://example.com/{i}", source="s", published="")
        for i, title in enumerate(["Today's Wordle hints", "Earthquake hits northwest China"])
    ]
    stories = top_stories(candidates, count=1, satire_domains=frozenset())
    assert [s.title for s in stories] == ["Earthquake hits northwest China"]
