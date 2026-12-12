# Document Retrieval and Similarity

**Group 5: Final Boss Raid Party**

A small search engine that ranks documents against a query using term frequency (TF), TF-IDF and cosine similarity. It is written in Python with only the standard library.

## How it works

1. **Preprocessing:** lowercase the text, keep letters only and remove stopwords.
2. **Vocabulary:** collect the unique terms from all documents.
3. **Vectors:** build a TF and a TF-IDF vector for each document and query.
4. **Ranking:** sort documents by cosine similarity to the query.

| Measure | Formula |
|---|---|
| TF | number of times a term appears |
| IDF | `ln(N / df)` |
| TF-IDF | `TF × IDF` |
| Cosine similarity | `(q · d) / (‖q‖ × ‖d‖)` |

`N` is the number of documents and `df` is the number of documents containing the term.

## Project files

| File | Description |
|---|---|
| `document_retrieval.py` | Source code |
| `retrieval.ipynb` | Step-by-step notebook |
| `documents.csv` | Six input documents |
| `queries.txt` | Input queries, one per line |

## Requirements

- Python 3.8 or later
- For the notebook: Jupyter, VS Code with the Jupyter extension, or Google Colab

## Reproducing the results

Download or clone this repository, then open a terminal in the project folder.

**Script**

```bash
python document_retrieval.py
```

Use `python3` if `python` is not recognized.

**Notebook**

Open `retrieval.ipynb` and choose **Run All**. In Google Colab, first upload `document_retrieval.py`, `documents.csv` and `queries.txt` to the Files panel.

## Results

Only documents with a score above zero are listed.

| Query | TF ranking | TF-IDF ranking |
|---|---|---|
| `fun game` | D1 (0.392), D4 (0.316) | D1 (0.342), D4 (0.153) |
| `guitar music` | D2 (0.632) | D2 (0.632) |
| `bin laden` | D6 (0.471), D3 (0.447), D5 (0.408) | D3 (0.216), D6 (0.203), D5 (0.182) |
| `epstein` | No match | No match |

For `bin laden`, TF-IDF moves D3 above D6. D6 has many terms found in no other document, which lengthens its vector and lowers its score.

## Zero vectors

A query with no terms in the vocabulary, such as `epstein`, produces a zero vector. Its cosine similarity would divide by zero, so the program sets the score to 0 and reports no match.

## Limitations

- No stemming, so `attack` and `attacks` are different terms.
- Possessives are split, so `Laden's` becomes `laden` and `s`.
- The stopword list is short, so words such as `to` and `for` remain.
- Matching is based on words only, not meaning.

## Changing the data

Edit `documents.csv` (put quotes around text containing commas) or `queries.txt`, then run again. The results above and the notebook's written answers will need updating.
