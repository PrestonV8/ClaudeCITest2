# Text Analyzer

A Python text analysis tool that goes well beyond a simple calculator, making
it a solid candidate for demonstrating CI pipelines.

## Features

- Word, sentence, paragraph, and character counts
- Flesch Reading Ease and Flesch-Kincaid Grade Level scores
- Syllable counting (heuristic)
- Lexicon-based sentiment analysis (positive / negative / neutral)
- Top-N most frequent non-stop words with a mini bar chart in the report
- Clean dataclass-based result object (`TextStats`)
- A `ReportFormatter` that renders a human-readable report

## Project layout

```
text_analyzer/
├── text_analyzer.py       # Application code
├── test_text_analyzer.py  # pytest unit tests
├── requirements.txt
└── README.md
```

## Running the app

```bash
python text_analyzer.py
```

## Running the tests

```bash
pip install pytest
pytest test_text_analyzer.py -v
```

## Why this is good for CI

| Concern | Coverage |
|---|---|
| Pure functions | `count_syllables`, `tokenize_words`, `split_sentences`, `split_paragraphs` |
| Class under test | `TextAnalyzer.analyze`, `ReportFormatter.format` |
| Happy-path | Correct counts, ranges, types |
| Edge-cases | Empty string, whitespace, non-string input |
| Sentiment direction | Positive / negative / neutral corpora |
| Output contract | Report contains expected sections and values |
