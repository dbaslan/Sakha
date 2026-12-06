import pandas as pd
import sqlite_utils

df = pd.read_parquet("sakha_latin_en.parquet")
df.insert(0, "id", range(1, len(df) + 1))

db = sqlite_utils.Database("sakha_corpus.db")
db["sentences"].insert_all(df.to_dict(orient="records"), pk="id", replace=True)

# Enable SQLite FTS5 full-text search on the text columns
search_cols = [c for c in ["sakha_latin", "english", "sah"] if c in df.columns]
db["sentences"].enable_fts(search_cols, create_triggers=True, tokenize="unicode61")

print(f"Built sakha_corpus.db with {len(df):,} rows and FTS on {search_cols}")