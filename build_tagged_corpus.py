import json
from pathlib import Path
from yakutmorph import YakutMorph
from yakutmorph.mappers import CoNLLU
import pandas as pd
import sqlite_utils
from tqdm import tqdm

INPUT_PARQUET = "sakha_latin_en.parquet"  # Ensure 'sah', 'sakha_latin', 'english' exist
DB_PATH = "sakha_tagged_corpus.db"
CHECKPOINT_JSONL = Path("tagged_checkpoint.jsonl")

morph = YakutMorph()
df = pd.read_parquet(INPUT_PARQUET)

done_ids = set()
if CHECKPOINT_JSONL.exists():
  with CHECKPOINT_JSONL.open("r", encoding="utf-8") as f:
    for line in f:
      if line.strip():
        rec = json.loads(line)
        done_ids.add(rec["sent_id"])

with CHECKPOINT_JSONL.open("a", encoding="utf-8") as ckpt:
  for idx, row in tqdm(
      df.iterrows(), total=len(df), desc="Tagging with yakutmorph"
  ):
    sent_id = int(idx) + 1
    if sent_id in done_ids:
      continue

    sah_text = row.get("sah") or ""
    sakha_lat = row.get("sakha_latin") or ""
    eng_text = row.get("english") or ""

    parsed = morph.parse(sah_text) if isinstance(sah_text, str) else None
    token_rows = []
    lemmas = []
    tags_flat = []
    conllu_str = ""

    if parsed is not None:
      conllu_str = str(CoNLLU(parsed))
      for tok in parsed.tokens:
        analysis_str = ""
        lemma = ""
        upos = ""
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
            root_tag = tok.morph.root.morpheme  # e.g., "аат+N"
            lemma = root_tag.split("+", 1)[0]
            ud_info = (tok.morph.root.reference or {}).get("ud", {})
            upos = ud_info.get("upos", "")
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
            "upos": upos,
            "analysis": analysis_str,
            "tags": " ".join(morph_tags),
            "confidence": confidence,
            "fst": fst_name,
        })

    record = {
        "sent_id": sent_id,
        "sah": sah_text,
        "sakha_latin": sakha_lat,
        "english": eng_text,
        "lemmas": " ".join(lemmas),
        "tags": " ".join(dict.fromkeys(tags_flat)),
        "conllu": conllu_str,
        "tokens": token_rows,
    }
    ckpt.write(json.dumps(record, ensure_ascii=False) + "\n")

# Load JSONL into SQLite with FTS5 indexes
if Path(DB_PATH).exists():
  Path(DB_PATH).unlink()

db = sqlite_utils.Database(DB_PATH)
sent_batch = []
tok_batch = []

with CHECKPOINT_JSONL.open("r", encoding="utf-8") as f:
  for line in f:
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
    ["sah", "sakha_latin", "english", "lemmas", "tags"],
    create_triggers=True,
    tokenize="unicode61",
)
db["tokens"].enable_fts(
    ["surface", "lemma", "upos", "analysis", "tags"],
    create_triggers=True,
    tokenize="unicode61",
)
db["tokens"].create_index(["lemma"])
db["tokens"].create_index(["tags"])
print("Done building", DB_PATH)