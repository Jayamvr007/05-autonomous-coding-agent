"""
TF-IDF (Term Frequency–Inverse Document Frequency) analysis on two paragraphs.
"""

import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


para1 = """Artificial intelligence is transforming the healthcare industry by helping doctors analyze medical data, detect diseases at an early stage, and make better treatment decisions. Machine learning models can process large amounts of patient information and provide valuable insights that improve the quality and efficiency of healthcare services."""

para2 = """The use of AI in medicine is making healthcare more efficient and intelligent. Advanced machine learning systems can examine patient records, assist with identifying illnesses, and support physicians in choosing appropriate treatments. These technologies enable healthcare professionals to make faster and more informed decisions."""


def preprocess(text: str) -> str:
    """Convert text to lowercase and remove punctuation."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_top_words(scores, feature_names, top_n=10):
    """Return the top N words sorted by TF-IDF score."""
    ranked = sorted(
        ((feature_names[i], scores[i]) for i in range(len(scores)) if scores[i] > 0),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked[:top_n]


def print_explanations():
    print("=" * 72)
    print("TF-IDF EXPLANATION")
    print("=" * 72)
    print(
        """
What TF-IDF is:
  TF-IDF combines two ideas:
    • Term Frequency (TF): how often a word appears in a document.
    • Inverse Document Frequency (IDF): how rare or distinctive a word is across
      the whole collection of documents.
  The final score is TF × IDF. Words that appear often in one document but rarely
  in others receive higher scores.

Why TF-IDF is commonly used in NLP:
  • It reduces the influence of very common words (for example, "the", "and"),
    especially when combined with stop-word filtering.
  • It highlights words that are distinctive to a specific document.
  • It is useful for search, document similarity, topic modeling, and text
    classification.

What a high TF-IDF score indicates:
  A high score means the word is important within that document relative to the
  rest of the corpus. It appears frequently in that paragraph and is not equally
  common across all paragraphs.

How TF-IDF differs from simple word frequency:
  • Word frequency counts only how many times a word appears in one document.
  • TF-IDF also considers whether the word appears in many other documents.
  • A word can have high frequency but low TF-IDF if it is common everywhere.
  • A word can have moderate frequency but high TF-IDF if it is distinctive.
"""
    )


def main():
    documents = [para1, para2]
    labels = ["Paragraph 1", "Paragraph 2"]
    cleaned_docs = [preprocess(doc) for doc in documents]

    vectorizer = TfidfVectorizer(
        lowercase=False,
        stop_words="english",
        token_pattern=r"(?u)\b\w+\b",
    )
    tfidf_matrix = vectorizer.fit_transform(cleaned_docs)
    feature_names = vectorizer.get_feature_names_out()

    print_explanations()

    print("=" * 72)
    print("PREPROCESSED TEXT")
    print("=" * 72)
    for label, text in zip(labels, cleaned_docs):
        print(f"\n{label}:\n{text}\n")

    print("=" * 72)
    print("TOP 10 WORDS BY TF-IDF SCORE (PER PARAGRAPH)")
    print("=" * 72)

    for doc_index, label in enumerate(labels):
        scores = tfidf_matrix[doc_index].toarray().flatten()
        top_words = get_top_words(scores, feature_names, top_n=10)

        print(f"\n{label}")
        print("-" * 40)
        print(f"{'Rank':<6}{'Word':<20}{'TF-IDF Score':>15}")
        print("-" * 40)
        for rank, (word, score) in enumerate(top_words, start=1):
            print(f"{rank:<6}{word:<20}{score:>15.4f}")

        df = pd.DataFrame(top_words, columns=["Word", "TF-IDF Score"])
        df.index = range(1, len(df) + 1)
        df.index.name = "Rank"
        print(f"\n{label} (pandas view):")
        print(df.to_string())

    print("\n" + "=" * 72)
    print("FULL TF-IDF MATRIX (ALL NON-ZERO SCORES)")
    print("=" * 72)

    rows = []
    for doc_index, label in enumerate(labels):
        scores = tfidf_matrix[doc_index].toarray().flatten()
        for i, score in enumerate(scores):
            if score > 0:
                rows.append(
                    {
                        "Paragraph": label,
                        "Word": feature_names[i],
                        "TF-IDF Score": round(score, 4),
                    }
                )

    full_df = pd.DataFrame(rows).sort_values(
        ["Paragraph", "TF-IDF Score"], ascending=[True, False]
    )
    print(full_df.to_string(index=False))


if __name__ == "__main__":
    main()
