"""Demo 6 - tokenize the cleaned text once and store it as binary shards that load fast.

What it does: cleans both collections (web pages and clinic notes), trains a 1,024-piece byte-level BPE tokenizer (the lesson 4 recipe) on the
cleaned text, adds an end-of-text id after every document, writes the ids as uint16 shards (2 bytes per id), reads them back, checks that
nothing changed, draws a training batch (inputs and targets one id apart) and mixes the two sources 80/20.
What it needs: only the Python standard library.
What to expect: ids stay below 1,025, so every id fits in 2 bytes; a shard of N tokens takes exactly 2N bytes; the round trip is exact; reading
the shards is much faster than tokenizing the text again (the seconds depend on your computer, the sizes do not).
Run it: python -m demos.d06_tokenize_and_shard
"""
import random
import time

from pipeline_lab.bpe import ByteBPE
from pipeline_lab.pipeline import DATA_DIR, read_jsonl, run_pipeline
from pipeline_lab.report import run_and_save, save_results
from pipeline_lab.shard import END_OF_TEXT, MixedLoader, dtype_for_vocab, get_batch, open_shard_mmap, read_shard, tokenize_documents, write_shards

VOCAB_SIZE = 1024
SHARD_TOKENS = 4096              # tiny on purpose; real runs use 100 million tokens per shard
SHARD_DIR = DATA_DIR / "shards"


def main():
    web, _, _, _ = run_pipeline(read_jsonl(DATA_DIR / "mini_web.jsonl"))
    names = (DATA_DIR / "patient_names.txt").read_text(encoding="utf-8").split("\n")[:-1]
    notes, _, _, _ = run_pipeline(read_jsonl(DATA_DIR / "clinical_notes.jsonl"), min_words=20, names=names)
    print(f"cleaned collections: {len(web)} web pages and {len(notes)} clinic notes")
    training_text = "\n".join(d["text"] for d in web + notes)
    tok = ByteBPE.train(training_text, VOCAB_SIZE)
    end_id = len(tok.vocab)
    tok.special = {END_OF_TEXT: end_id}
    tok.save(DATA_DIR / "results" / "pretraining_bpe_1024.json")
    typecode, width = dtype_for_vocab(end_id + 1)
    print(f"tokenizer: {len(tok.vocab)} pieces + the end-of-text id {end_id}; largest id {end_id}, below 65,536, so each id takes {width} bytes (uint16)")
    streams, summary = {}, {}
    for name, docs in (("web", web), ("clinical", notes)):
        start = time.perf_counter()
        ids = tokenize_documents(tok, docs, end_id)
        tokenize_s = time.perf_counter() - start
        words = sum(len(d["text"].split()) for d in docs)
        files = write_shards(ids, SHARD_DIR, name, SHARD_TOKENS, typecode)
        start = time.perf_counter()
        back = [t for f in files for t in read_shard(SHARD_DIR / f["file"], typecode)]
        read_s = time.perf_counter() - start
        assert back == ids, "round trip failed"
        streams[name] = ids
        summary[name] = {"documents": len(docs), "words": words, "tokens": len(ids), "tokens_per_word": len(ids) / words, "shards": len(files),
                         "shard_tokens": [f["tokens"] for f in files], "bytes": sum(f["bytes"] for f in files), "tokenize_ms": tokenize_s * 1000,
                         "read_ms": read_s * 1000}
        print(f"\n{name}: {len(docs)} documents, {words:,} words -> {len(ids):,} tokens ({len(ids) / words:.2f} per word)")
        for f in files:
            print(f"  {f['file']}: {f['tokens']:,} tokens, {f['bytes']:,} bytes (= 2 x {f['tokens']:,}), sha256 {f['sha256'][:12]}...")
        print(f"  round trip: the ids read back are identical ({len(back):,} ids)")
        print(f"  tokenizing the text again took {tokenize_s * 1000:.1f} ms; reading the shards took {read_s * 1000:.2f} ms")
    mapped, view = open_shard_mmap(SHARD_DIR / "web_000.bin", typecode)
    print(f"\nmapped web_000.bin without copying: {len(view):,} ids, first five {list(view[:5])}")
    view.release()
    mapped.close()
    rng = random.Random(0)
    x, y = get_batch(streams["web"], block_size=8, batch_size=2, rng=rng)
    print("\none training batch (block size 8, batch size 2):")
    for row in range(2):
        print(f"  inputs  {x[row]}\n  targets {y[row]}   (every target is the id after its input)")
    loader = MixedLoader(streams, {"web": 0.8, "clinical": 0.2}, block_size=64, batch_size=4, seed=1)
    picks = [loader.next_batch()[0] for _ in range(100)]
    print(f"\n100 batches with weights web 0.8 and clinical 0.2 came from: web {picks.count('web')}, clinical {picks.count('clinical')}")
    int64_bytes = 8 * sum(s["tokens"] for s in summary.values())
    all_bytes = sum(s["bytes"] for s in summary.values())
    print(f"all shards: {all_bytes:,} bytes; as 8-byte whole numbers they would take {int64_bytes:,} bytes ({int64_bytes // all_bytes} times more)")
    save_results("d06_tokenize_and_shard", {"vocab_pieces": len(tok.vocab), "end_id": end_id, "bytes_per_id": width, "streams": summary,
                                            "mixed_batches": {"web": picks.count("web"), "clinical": picks.count("clinical")}, "all_bytes": all_bytes,
                                            "int64_bytes": int64_bytes})


if __name__ == "__main__":
    run_and_save("d06_tokenize_and_shard", main)
