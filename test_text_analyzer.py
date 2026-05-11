"""
test_text_analyzer.py
Unit tests for text_analyzer.py — designed to be run with pytest.
"""

import pytest
from text_anayzer import (
    TextAnalyzer,
    ReportFormatter,
    TextStats,
    count_syllables,
    tokenize_words,
    split_sentences,
    split_paragraphs,
)

# ---------------------------------------------------------------------------
# count_syllables
# ---------------------------------------------------------------------------


class TestCountSyllables:
    def test_single_vowel(self):
        assert count_syllables("a") == 1

    def test_simple_words(self):
        assert count_syllables("cat") == 1
        assert count_syllables("open") == 2
        assert count_syllables("beautiful") == 3

    def test_silent_e(self):
        # "make" → 1 syllable  (silent e subtracted)
        assert count_syllables("make") == 1

    def test_empty_string(self):
        assert count_syllables("") == 0

    def test_punctuation_stripped(self):
        # Trailing punctuation should not affect the count
        assert count_syllables("hello.") == count_syllables("hello")

    def test_minimum_one_syllable(self):
        # Every real word has at least one syllable
        assert count_syllables("the") >= 1


# ---------------------------------------------------------------------------
# tokenize_words
# ---------------------------------------------------------------------------


class TestTokenizeWords:
    def test_basic(self):
        assert tokenize_words("Hello, World!") == ["hello", "world"]

    def test_numbers_excluded(self):
        tokens = tokenize_words("There are 3 apples.")
        assert "3" not in tokens
        assert "apples" in tokens

    def test_empty_string(self):
        assert tokenize_words("") == []

    def test_apostrophe_kept(self):
        tokens = tokenize_words("it's a test")
        assert "it's" in tokens

    def test_case_folding(self):
        tokens = tokenize_words("Python PYTHON python")
        assert all(t == "python" for t in tokens)


# ---------------------------------------------------------------------------
# split_sentences
# ---------------------------------------------------------------------------


class TestSplitSentences:
    def test_period(self):
        result = split_sentences("Hello. World.")
        assert len(result) == 2

    def test_question_mark(self):
        result = split_sentences("Is this right? Yes it is.")
        assert len(result) == 2

    def test_exclamation(self):
        result = split_sentences("Wow! That is great!")
        assert len(result) == 2

    def test_empty_string(self):
        assert split_sentences("") == []

    def test_no_punctuation(self):
        # A single sentence with no ending punctuation
        result = split_sentences("This has no ending punctuation")
        assert len(result) == 1


# ---------------------------------------------------------------------------
# split_paragraphs
# ---------------------------------------------------------------------------


class TestSplitParagraphs:
    def test_two_paragraphs(self):
        text = "First paragraph.\n\nSecond paragraph."
        assert len(split_paragraphs(text)) == 2

    def test_single_paragraph(self):
        text = "Only one paragraph here."
        assert len(split_paragraphs(text)) == 1

    def test_empty_string(self):
        assert split_paragraphs("") == []


# ---------------------------------------------------------------------------
# TextAnalyzer.analyze — happy path
# ---------------------------------------------------------------------------

SAMPLE = (
    "Python is a great programming language. "
    "It is simple and beautiful. "
    "Many developers love Python."
)


class TestTextAnalyzerAnalyze:
    def setup_method(self):
        self.analyzer = TextAnalyzer(top_n=5)

    def test_returns_textstats(self):
        result = self.analyzer.analyze(SAMPLE)
        assert isinstance(result, TextStats)

    def test_word_count_positive(self):
        result = self.analyzer.analyze(SAMPLE)
        assert result.word_count > 0

    def test_sentence_count(self):
        result = self.analyzer.analyze(SAMPLE)
        assert result.sentence_count == 3

    def test_unique_words_lte_word_count(self):
        result = self.analyzer.analyze(SAMPLE)
        assert result.unique_words <= result.word_count

    def test_char_count(self):
        result = self.analyzer.analyze(SAMPLE)
        assert result.char_count == len(SAMPLE)

    def test_char_count_no_spaces_lt_char_count(self):
        result = self.analyzer.analyze(SAMPLE)
        assert result.char_count_no_spaces < result.char_count

    def test_avg_word_length_positive(self):
        result = self.analyzer.analyze(SAMPLE)
        assert result.avg_word_length > 0

    def test_flesch_ease_in_range(self):
        result = self.analyzer.analyze(SAMPLE)
        assert 0.0 <= result.flesch_reading_ease <= 100.0

    def test_flesch_kincaid_non_negative(self):
        result = self.analyzer.analyze(SAMPLE)
        assert result.flesch_kincaid_grade >= 0.0

    def test_top_words_list(self):
        result = self.analyzer.analyze(SAMPLE)
        assert isinstance(result.top_words, list)
        assert len(result.top_words) <= 5

    def test_top_words_sorted_descending(self):
        result = self.analyzer.analyze(SAMPLE)
        counts = [freq for _, freq in result.top_words]
        assert counts == sorted(counts, reverse=True)

    def test_sentiment_label_valid(self):
        result = self.analyzer.analyze(SAMPLE)
        assert result.sentiment_label in ("positive", "negative", "neutral")

    def test_sentiment_score_range(self):
        result = self.analyzer.analyze(SAMPLE)
        assert -1.0 <= result.sentiment_score <= 1.0


# ---------------------------------------------------------------------------
# TextAnalyzer.analyze — sentiment direction
# ---------------------------------------------------------------------------


class TestSentiment:
    def setup_method(self):
        self.analyzer = TextAnalyzer()

    def test_positive_text(self):
        text = "This is excellent! Amazing and wonderful. I love it. Great success."
        result = self.analyzer.analyze(text)
        assert result.sentiment_label == "positive"
        assert result.sentiment_score > 0

    def test_negative_text(self):
        text = "This is terrible and awful. A horrible disaster. Bad and broken."
        result = self.analyzer.analyze(text)
        assert result.sentiment_label == "negative"
        assert result.sentiment_score < 0

    def test_neutral_text(self):
        # Purely factual / no sentiment words
        text = "The file contains data. The server processed the request."
        result = self.analyzer.analyze(text)
        assert result.sentiment_label == "neutral"
        assert result.sentiment_score == 0.0


# ---------------------------------------------------------------------------
# TextAnalyzer.analyze — error handling
# ---------------------------------------------------------------------------


class TestAnalyzeErrors:
    def setup_method(self):
        self.analyzer = TextAnalyzer()

    def test_empty_string_raises(self):
        with pytest.raises(ValueError):
            self.analyzer.analyze("")

    def test_whitespace_only_raises(self):
        with pytest.raises(ValueError):
            self.analyzer.analyze("   \n\t  ")

    def test_non_string_raises_type_error(self):
        with pytest.raises(TypeError):
            self.analyzer.analyze(12345)

    def test_none_raises_type_error(self):
        with pytest.raises(TypeError):
            self.analyzer.analyze(None)


# ---------------------------------------------------------------------------
# ReportFormatter
# ---------------------------------------------------------------------------


class TestReportFormatter:
    def setup_method(self):
        self.stats = TextAnalyzer().analyze(SAMPLE)

    def test_returns_string(self):
        report = ReportFormatter.format(self.stats)
        assert isinstance(report, str)

    def test_contains_key_sections(self):
        report = ReportFormatter.format(self.stats)
        assert "Basic Counts" in report
        assert "Readability" in report
        assert "Sentiment" in report
        assert "Top Words" in report

    def test_custom_title(self):
        report = ReportFormatter.format(self.stats, title="My Custom Report")
        assert "My Custom Report" in report

    def test_word_count_in_report(self):
        report = ReportFormatter.format(self.stats)
        assert str(self.stats.word_count) in report
