import json
from pathlib import Path
import re
import unicodedata
import ctranslate2
from yakutmorph import YakutMorph
from yakutmorph.mappers import CoNLLU
import pandas as pd
import sqlite_utils
from tqdm import tqdm
import transformers

INPUT_PARQUET = "sakha-russian.parquet"
MODEL_DIR = "./opus-mt-ru-en-ct2"
RU_CACHE_FILE = Path("ru_en_cache.json")
TAG_CHECKPOINT_JSONL = Path("tagged_checkpoint.jsonl")
DB_PATH = "sakha_tagged_corpus.db"

MAX_ROWS = None  # Set to e.g. 50 for a quick test run; None for all rows
BATCH_SIZE = 128
SAVE_EVERY = 2000

# Full IPA mapping for Sakha Cyrillic
SAKH_TO_IPA = {
    # Multi-character sequences first
    "дь": "ɟ",
    "нь": "ɲ",
    "щ": "ʃtʃ",
    # Vowels
    "а": "a",
    "е": "e",
    "ё": "jo",
    "и": "i",
    "о": "o",
    "ө": "ø",
    "у": "u",
    "ү": "y",
    "ы": "ɯ",
    "э": "e",
    "ю": "ju",
    "я": "ja",
    # Consonants & modifiers
    "б": "b",
    "в": "v",
    "г": "ɡ",
    "ҕ": "ɣ",
    "д": "d",
    "ж": "ʒ",
    "з": "z",
    "й": "j",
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
    "ч": "tʃ",
    "ш": "ʃ",
    "ъ": "ʔ",
    "ь": "ʲ",
}
SORTED_KEYS = sorted(SAKH_TO_IPA.keys(), key=len, reverse=True)
IPA_VOWELS = set("aeioøuyɯ")


def to_sakha_ipa(text: str, mark_length: bool = True) -> str:
  if not isinstance(text, str) or not text:
    return ""
  text = unicodedata.normalize("NFC", text)
  out = []
  i = 0
  n = len(text)
  while i < n:
    matched = False
    for k in SORTED_KEYS:
      chunk = text[i : i + len(k)]
      if chunk.lower() == k:
        out.append(SAKH_TO_IPA[k])
        i += len(k)
        matched = True
        break
    if not matched:
      out.append(text[i])
      i += 1

  ipa_str = "".join(out)
  if mark_length:
    # Convert doubled identical IPA vowels (e.g. "aa", "øø", "ɯɯ") to "<v>ː"
    ipa_str = re.sub(
        r"([aeioøuyɯ])\1",
        lambda m: f"{m.group(1)}ː",
        ipa_str,
    )
  return ipa_str


def translate_missing_ru(ru_series: pd.Series) -> dict[str, str]:
  cache = (
      json.loads(RU_CACHE_FILE.read_text(encoding="utf-8"))
      if RU_CACHE_FILE.exists()
      else {}
  )
  unique_ru = [
      t
      for t in ru_series.dropna().unique()
      if isinstance(t, str) and t.strip() and t not in cache
  ]
  if not unique_ru:
    return cache

  translator = ctranslate2.Translator(
      MODEL_DIR,
      device="cpu",
      compute_type="int8",
      inter_threads=4,
      intra_threads=1,
  )
  tokenizer = transformers.MarianTokenizer.from_pretrained(MODEL_DIR)

  since_save = 0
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
        tokenized, beam_size=2, max_batch_size=BATCH_SIZE
    )
    for src, res in zip(batch, results):
      cache[src] = tokenizer.decode(
          tokenizer.convert_tokens_to_ids(res.hypotheses[0]),
          skip_special_tokens=True,
      )
    since_save += len(batch)
    if since_save >= SAVE_EVERY:
      RU_CACHE_FILE.write_text(
          json.dumps(cache, ensure_ascii=False), encoding="utf-8"
      )
      since_save = 0

  RU_CACHE_FILE.write_text(
      json.dumps(cache, ensure_ascii=False), encoding="utf-8"
  )
  return cache


def main():
  df = pd.read_parquet(INPUT_PARQUET)
  if MAX_ROWS is not None:
    df = df.iloc[:MAX_ROWS].copy()

  sah_col = "sah" if "sah" in df.columns else df.columns[0]
  ru_col = "ru" if "ru" in df.columns else df.columns[1]

  df["sakha_ipa"] = df[sah_col].map(lambda s: to_sakha_ipa(s, mark_length=True))
  ru_cache = translate_missing_ru(df[ru_col])
  df["english"] = df[ru_col].map(
      lambda x: ru_cache.get(x, "") if isinstance(x, str) else ""
  )

  morph = YakutMorph()
  done_ids = set()
  if TAG_CHECKPOINT_JSONL.exists():
    with TAG_CHECKPOINT_JSONL.open("r", encoding="utf-8") as f:
      for line in f:
        if line.strip():
          done_ids.add(json.loads(line)["sent_id"])

  with TAG_CHECKPOINT_JSONL.open("a", encoding="utf-8") as ckpt:
    for idx, row in tqdm(
        df.iterrows(), total=len(df), desc="Tagging with yakutmorph"
    ):
      sent_id = int(idx) + 1
      if sent_id in done_ids:
        continue

      sah_text = row[sah_col] if isinstance(row[sah_col], str) else ""
      sakha_ipa = row["sakha_ipa"]
      ru_text = row[ru_col] if isinstance(row[ru_col], str) else ""
      eng_text = row["english"]

      parsed = morph.parse(sah_text) if sah_text.strip() else None
      token_rows = []
      lemmas = []
      tags_flat = []
      conllu_str = ""

      if parsed is not None:
        conllu_str = str(CoNLLU(parsed))
        for tok in parsed.tokens:
          analysis_str = ""
          lemma = ""
          ud_feats = ""
          morph_tags = []
          confidence = None
          fst_name = ""

          if tok.has_morph and tok.morph is not None:
            analysis_str = str(tok.morph)
            confidence = (
                float(tok.analyses.confidence) if tok.analyses else None
            )
            fst_name = str(tok.analyses.fst) if tok.analyses else ""

            if tok.morph.root is not None:
              root_tag = tok.morph.root.morpheme
              lemma = root_tag.split("+", 1)[0]
              ud_dict = (tok.morph.root.reference or {}).get("ud") or {}
              if ud_dict:
                ud_feats = "|".join(f"{k}={v}" for k, v in ud_dict.items())
              if "+" in root_tag:
                morph_tags.append(root_tag.split("+", 1)[1])

            for ig in tok.morph.infl_groups:
              for aff in ig.affixes:
                tag_clean = aff.morpheme.lstrip("+")
                if tag_clean:
                  morph_tags.append(tag_clean)

            if lemma:
              lemmas.append(lemma)
            tags_flat.extend(morph_tags)

          token_rows.append({
              "sent_id": sent_id,
              "token_pos": tok.pos,
              "surface": tok.surface,
              "token_type": tok.type,
              "lemma": lemma,
              "ud_feats": ud_feats,
              "analysis": analysis_str,
              "tags": " ".join(morph_tags),
              "confidence": confidence,
              "fst": fst_name,
          })

      record = {
          "sent_id": sent_id,
          "sah": sah_text,
          "sakha_ipa": sakha_ipa,
          "ru": ru_text,
          "english": eng_text,
          "lemmas": " ".join(lemmas),
          "tags": " ".join(dict.fromkeys(tags_flat)),
          "conllu": conllu_str,
          "tokens": token_rows,
      }
      ckpt.write(json.dumps(record, ensure_ascii=False) + "\n")

  if Path(DB_PATH).exists():
    Path(DB_PATH).unlink()

  db = sqlite_utils.Database(DB_PATH)
  sent_batch, tok_batch = [], []

  with TAG_CHECKPOINT_JSONL.open("r", encoding="utf-8") as f:
    for line in f:
      if not line.strip():
        continue
      rec = json.loads(line)
      toks = rec.pop("tokens")
      sent_batch.append(rec)
      tok_batch.extend(toks)
      if len(sent_batch) >= 5000:
        db["sentences"].insert_all(sent_batch, pk="sent_id")
        sent_batch.clear()
      if len(tok_batch) >= 25000:
        db["tokens"].insert_all(tok_batch, pk=("sent_id", "token_pos"))
        tok_batch.clear()

  if sent_batch:
    db["sentences"].insert_all(sent_batch, pk="sent_id")
  if tok_batch:
    db["tokens"].insert_all(tok_batch, pk=("sent_id", "token_pos"))

  db["sentences"].enable_fts(
      ["sah", "sakha_ipa", "ru", "english", "lemmas", "tags"],
      create_triggers=True,
      tokenize="unicode61",
  )
  db["tokens"].enable_fts(
      ["surface", "lemma", "analysis", "tags"],
      create_triggers=True,
      tokenize="unicode61",
  )
  db["tokens"].create_index(["lemma"])
  db["tokens"].create_index(["tags"])
  print(f"Done! Built {DB_PATH}")


if __name__ == "__main__":
  main()