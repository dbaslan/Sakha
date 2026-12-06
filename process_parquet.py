import json
from pathlib import Path
import ctranslate2
import pandas as pd
from tqdm import tqdm
import transformers

INPUT_FILE = "sakha-russian.parquet"
OUTPUT_FILE = "sakha_latin_en.parquet"
MODEL_DIR = "./opus-mt-ru-en-ct2"
CACHE_FILE = Path("ru_en_cache.json")

MAX_ROWS = None  # Set to an integer (e.g., 5 or 1000) to only process the first x rows; keep None for all rows
BATCH_SIZE = 128  # Optimal for CTranslate2 CPU batching
SAVE_EVERY = 2000  # Checkpoint interval

# 1. Sakha Cyrillic -> Latin map (Turkish orthography + IPA hybrid)
SAKH_TO_LATIN = {
    # Multi-character sequences first
    "дь": "gy",
    "нь": "ɲ",
    # Vowels (Turkish orthography + ı)
    "а": "a",
    "е": "e",
    "ё": "yo",
    "и": "i",
    "о": "o",
    "ө": "ö",
    "у": "u",
    "ү": "ü",
    "ы": "ı",
    "э": "e",
    "ю": "yu",
    "я": "ya",
    # Consonants (Turkish orthography + IPA precision)
    "б": "b",
    "в": "v",
    "г": "g",
    "ҕ": "ğ",  # Swap to "ɣ" if you want stricter IPA over Turkish "ğ"
    "д": "d",
    "ж": "j",  # [ʒ] as in Turkish "j"; й is mapped to "y"
    "з": "z",
    "й": "y",
    "к": "k",
    "л": "l",
    "м": "m",
    "н": "n",
    "ҥ": "ŋ",
    "п": "p",
    "р": "r",
    "с": "s",
    "һ": "h",
    "т": "t",
    "ф": "f",
    "х": "x",
    "ц": "ts",
    "ч": "ç",
    "ш": "ş",
    "щ": "şç",
    "ъ": "",
    "ь": "ʲ",
}
SORTED_KEYS = sorted(SAKH_TO_LATIN.keys(), key=len, reverse=True)


def transliterate_sakha(text: str) -> str:
  if not isinstance(text, str) or not text:
    return ""
  out = []
  i = 0
  n = len(text)
  while i < n:
    matched = False
    for k in SORTED_KEYS:
      chunk = text[i : i + len(k)]
      if chunk.lower() == k:
        val = SAKH_TO_LATIN[k]
        if chunk.isupper() and len(val) > 1:
          val = val.upper()
        elif chunk[0].isupper() and val:
          val = val[0].upper() + val[1:]
        out.append(val)
        i += len(k)
        matched = True
        break
    if not matched:
      out.append(text[i])
      i += 1
  return "".join(out)


def main():
  df = pd.read_parquet(INPUT_FILE)
  if MAX_ROWS is not None:
    df = df.iloc[:MAX_ROWS].copy()

  sakha_col, ru_col = df.columns[0], df.columns[1]
  print(f"Loaded {len(df):,} rows. Columns: {sakha_col!r}, {ru_col!r}")

  # Transliterate Sakha
  print("Transliterating Sakha to Latin...")
  df["sakha_latin"] = df[sakha_col].map(transliterate_sakha)

  # Load existing translation cache if resuming
  cache = (
      json.loads(CACHE_FILE.read_text(encoding="utf-8"))
      if CACHE_FILE.exists()
      else {}
  )
  unique_ru = [
      t
      for t in df[ru_col].dropna().unique()
      if isinstance(t, str) and t.strip() and t not in cache
  ]
  print(
      f"Unique Russian strings remaining to translate: {len(unique_ru):,}"
      f" (cached: {len(cache):,})"
  )

  if unique_ru:
    translator = ctranslate2.Translator(
        MODEL_DIR,
        device="cpu",
        compute_type="int8",
        inter_threads=4,
        intra_threads=1,
    )
    tokenizer = transformers.MarianTokenizer.from_pretrained(MODEL_DIR)
    # tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_DIR)

    since_last_save = 0
    for start in tqdm(
        range(0, len(unique_ru), BATCH_SIZE), desc="Translating RU->EN"
    ):
      batch = unique_ru[start : start + BATCH_SIZE]
      tokenized = [
          tokenizer.convert_ids_to_tokens(
              tokenizer.encode(text, truncation=True, max_length=512)
          )
          for text in batch
      ]
      results = translator.translate_batch(
          tokenized,
          beam_size=2,
          max_batch_size=BATCH_SIZE,
      )
      for src, res in zip(batch, results):
        tgt_tokens = res.hypotheses[0]
        cache[src] = tokenizer.decode(
            tokenizer.convert_tokens_to_ids(tgt_tokens),
            skip_special_tokens=True,
        )

      since_last_save += len(batch)
      if since_last_save >= SAVE_EVERY:
        CACHE_FILE.write_text(
            json.dumps(cache, ensure_ascii=False), encoding="utf-8"
        )
        since_last_save = 0

    CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

  df["english"] = df[ru_col].map(
      lambda x: cache.get(x, "") if isinstance(x, str) else ""
  )

  out_df = df[["sakha_latin", "english"]]
  out_df.to_parquet(OUTPUT_FILE, index=False)
  print(f"Done! Saved {len(out_df):,} rows to {OUTPUT_FILE}")


if __name__ == "__main__":
  main()