"""
text_analyzer.py
A text analysis tool that computes readability scores, word frequency,
sentence statistics, and basic sentiment indicators.
"""

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class TextStats:
    char_count: int = 0
    char_count_no_spaces: int = 0
    word_count: int = 0
    sentence_count: int = 0
    paragraph_count: int = 0
    unique_words: int = 0
    avg_word_length: float = 0.0
    avg_sentence_length: float = 0.0  # words per sentence
    syllable_count: int = 0
    flesch_reading_ease: float = 0.0
    flesch_kincaid_grade: float = 0.0
    top_words: List[Tuple[str, int]] = field(default_factory=list)
    sentiment_score: float = 0.0  # -1.0 (negative) to +1.0 (positive)
    sentiment_label: str = "neutral"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

POSITIVE_WORDS = {
    "good",
    "great",
    "excellent",
    "amazing",
    "wonderful",
    "fantastic",
    "happy",
    "joy",
    "love",
    "best",
    "brilliant",
    "awesome",
    "outstanding",
    "superb",
    "perfect",
    "nice",
    "positive",
    "success",
    "win",
    "beautiful",
}

NEGATIVE_WORDS = {
    "bad",
    "terrible",
    "horrible",
    "awful",
    "worst",
    "hate",
    "sad",
    "failure",
    "poor",
    "negative",
    "ugly",
    "broken",
    "wrong",
    "fail",
    "disaster",
    "problem",
    "issue",
    "error",
    "bug",
    "crash",
}

STOP_WORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "with",
    "by",
    "from",
    "is",
    "it",
    "its",
    "was",
    "are",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "will",
    "would",
    "could",
    "should",
    "may",
    "might",
    "shall",
    "this",
    "that",
    "these",
    "those",
    "i",
    "you",
    "he",
    "she",
    "we",
    "they",
    "me",
    "him",
    "her",
    "us",
    "them",
}


def count_syllables(word: str) -> int:
    """
    Estimate the syllable count of a word using a heuristic approach.
    Handles silent-e, vowel clusters, and common suffixes.
    """
    word = word.lower().strip(".,!?;:\"'")
    if not word:
        return 0

    # Count vowel groups as syllable nuclei
    vowels = "aeiouy"
    count = 0
    prev_vowel = False

    for ch in word:
        is_vowel = ch in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel

    # Subtract silent trailing 'e'
    if word.endswith("e") and len(word) > 2 and word[-2] not in vowels:
        count -= 1

    # Every word has at least one syllable
    return max(1, count)


def tokenize_words(text: str) -> List[str]:
    """Return a list of lowercase alphabetic tokens."""
    return re.findall(r"[a-zA-Z']+", text.lower())


def split_sentences(text: str) -> List[str]:
    """Split text into sentences on '.', '!', or '?'."""
    sentences = re.split(r"[.!?]+", text)
    return [s.strip() for s in sentences if s.strip()]


def split_paragraphs(text: str) -> List[str]:
    """Split text into paragraphs on blank lines."""
    paragraphs = re.split(r"\n\s*\n", text)
    return [p.strip() for p in paragraphs if p.strip()]


# ---------------------------------------------------------------------------
# Core analyser
# ---------------------------------------------------------------------------


class TextAnalyzer:
    """Analyse a piece of text and return a TextStats summary."""

    def __init__(self, top_n: int = 10):
        self.top_n = top_n

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def analyze(self, text: str) -> TextStats:
        """
        Run all analyses and return a populated TextStats object.

        Parameters
        ----------
        text : str
            The text to analyse.  May be multiple paragraphs.

        Returns
        -------
        TextStats
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected str, got {type(text).__name__}")
        if not text.strip():
            raise ValueError("Input text must not be empty.")

        stats = TextStats()

        words = tokenize_words(text)
        sentences = split_sentences(text)
        paragraphs = split_paragraphs(text)

        stats.char_count = len(text)
        stats.char_count_no_spaces = len(text.replace(" ", "").replace("\n", ""))
        stats.word_count = len(words)
        stats.sentence_count = max(len(sentences), 1)
        stats.paragraph_count = max(len(paragraphs), 1)
        stats.unique_words = len(set(words))

        stats.avg_word_length = self._avg_word_length(words)
        stats.avg_sentence_length = stats.word_count / stats.sentence_count

        stats.syllable_count = sum(count_syllables(w) for w in words)

        stats.flesch_reading_ease = self._flesch_ease(
            stats.word_count, stats.sentence_count, stats.syllable_count
        )
        stats.flesch_kincaid_grade = self._flesch_kincaid(
            stats.word_count, stats.sentence_count, stats.syllable_count
        )

        stats.top_words = self._top_words(words)
        stats.sentiment_score, stats.sentiment_label = self._sentiment(words)

        return stats

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _avg_word_length(words: List[str]) -> float:
        if not words:
            return 0.0
        return sum(len(w) for w in words) / len(words)

    @staticmethod
    def _flesch_ease(words: int, sentences: int, syllables: int) -> float:
        """Flesch Reading Ease score (0–100; higher = easier)."""
        if words == 0 or sentences == 0:
            return 0.0
        score = 206.835 - 1.015 * (words / sentences) - 84.6 * (syllables / words)
        return round(max(0.0, min(100.0, score)), 2)

    @staticmethod
    def _flesch_kincaid(words: int, sentences: int, syllables: int) -> float:
        """Flesch-Kincaid Grade Level."""
        if words == 0 or sentences == 0:
            return 0.0
        grade = 0.39 * (words / sentences) + 11.8 * (syllables / words) - 15.59
        return round(max(0.0, grade), 2)

    def _top_words(self, words: List[str]) -> List[Tuple[str, int]]:
        """Most frequent non-stop words."""
        filtered = [w for w in words if w not in STOP_WORDS and len(w) > 1]
        return Counter(filtered).most_common(self.top_n)

    @staticmethod
    def _sentiment(words: List[str]) -> Tuple[float, str]:
        """
        Naïve lexicon-based sentiment.
        Returns a score in [-1, 1] and a label.
        """
        pos = sum(1 for w in words if w in POSITIVE_WORDS)
        neg = sum(1 for w in words if w in NEGATIVE_WORDS)
        total = pos + neg

        if total == 0:
            return 0.0, "neutral"

        score = round((pos - neg) / total, 4)

        if score > 0.2:
            label = "positive"
        elif score < -0.2:
            label = "negative"
        else:
            label = "neutral"

        return score, label


# ---------------------------------------------------------------------------
# Report formatter
# ---------------------------------------------------------------------------


class ReportFormatter:
    """Turn a TextStats object into a human-readable report string."""

    @staticmethod
    def format(stats: TextStats, title: str = "Text Analysis Report") -> str:
        bar = "=" * 50
        lines = [
            bar,
            f"  {title}",
            bar,
            "",
            "── Basic Counts ──────────────────────────────────",
            f"  Characters (total)   : {stats.char_count:,}",
            f"  Characters (no space): {stats.char_count_no_spaces:,}",
            f"  Words                : {stats.word_count:,}",
            f"  Unique words         : {stats.unique_words:,}",
            f"  Sentences            : {stats.sentence_count:,}",
            f"  Paragraphs           : {stats.paragraph_count:,}",
            "",
            "── Averages ──────────────────────────────────────",
            f"  Avg word length      : {stats.avg_word_length:.2f} chars",
            f"  Avg sentence length  : {stats.avg_sentence_length:.2f} words",
            f"  Total syllables      : {stats.syllable_count:,}",
            "",
            "── Readability ───────────────────────────────────",
            f"  Flesch Reading Ease  : {stats.flesch_reading_ease:.1f} / 100",
            f"  {ReportFormatter._ease_label(stats.flesch_reading_ease)}",
            f"  Flesch-Kincaid Grade : {stats.flesch_kincaid_grade:.1f}",
            "",
            "── Sentiment ─────────────────────────────────────",
            f"  Score                : {stats.sentiment_score:+.4f}"
            f"  ({stats.sentiment_label})",
            "",
            "── Top Words ─────────────────────────────────────",
        ]

        for rank, (word, freq) in enumerate(stats.top_words, 1):
            bar_len = int(freq / max(c for _, c in stats.top_words) * 20)
            lines.append(f"  {rank:>2}. {word:<18} {freq:>4}  {'█' * bar_len}")

        lines.append("=" * 50)
        return "\n".join(lines)

    @staticmethod
    def _ease_label(score: float) -> str:
        if score >= 90:
            return "      (Very Easy — 5th grade)"
        if score >= 80:
            return "      (Easy — 6th grade)"
        if score >= 70:
            return "      (Fairly Easy — 7th grade)"
        if score >= 60:
            return "      (Standard — 8–9th grade)"
        if score >= 50:
            return "      (Fairly Difficult — 10–12th grade)"
        if score >= 30:
            return "      (Difficult — College level)"
        return "      (Very Confusing — Professional)"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

SAMPLE_TEXT = """
Python is a high-level, general-purpose programming language. Its design
philosophy emphasises code readability with the use of significant indentation.
Python is dynamically typed and garbage-collected. It supports multiple
programming paradigms, including structured, object-oriented and functional
programming.

Python was created by Guido van Rossum and first released in 1991. It has
since become one of the most popular programming languages in the world.
The language is widely used in web development, data science, artificial
intelligence, and automation. Many developers love Python for its simplicity
and elegance. The community is fantastic and the ecosystem is truly amazing.

Despite its ease of use, Python is a powerful language. Some critics argue
that its dynamic typing can lead to bugs and errors that are difficult to
trace. Performance-critical applications may also suffer from slow execution
compared to compiled languages. However, the wonderful ecosystem of libraries
and tools makes Python an excellent choice for rapid development.
"""


def main():
    analyzer = TextAnalyzer(top_n=10)
    stats = analyzer.analyze(SAMPLE_TEXT)
    report = ReportFormatter.format(stats)
    print(report)


if __name__ == "__main__":
    main()
