"""Full RAG question answering on a local NVIDIA GPU.

Pipeline: question -> bge retrieval (FAISS index) -> top-k passages
-> Qwen2.5-7B-Instruct generates an answer grounded in those passages,
citing the PMID of every claim -> answer + source list printed.

The LLM runs locally on an NVIDIA GPU via transformers:
  - VRAM >= 15 GB: bf16 weights (~15 GB)
  - VRAM 8-15 GB:  4-bit NF4 quantization via bitsandbytes (~5.5 GB)
  - VRAM < 8 GB:   too small for 7B, pass --model Qwen/Qwen2.5-3B-Instruct

Design notes:
  - The prompt forbids using outside knowledge: if the passages do not
    contain the answer, the model must say so. That instruction plus
    mandatory PMID citations is the basic anti-hallucination setup.
  - Greedy decoding (do_sample=False): factual QA wants the most likely
    answer, reproducibly, not a creative one.
  - Retrieval reuses search.py's convention: bge query prefix on the
    question side only, normalized inner product = cosine similarity.

Usage:
    python3 scripts/ask.py                              # interactive loop
    python3 scripts/ask.py --q "What did CREDENCE show?"  # single question
    python3 scripts/ask.py --q "..." --k 5 --model Qwen/Qwen2.5-3B-Instruct
"""
import argparse
import json

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"

SYSTEM_PROMPT = (
    "You are a research assistant answering questions about diabetic "
    "kidney disease using only the numbered passages provided below. "
    "Rules: (1) Use only facts from the passages. (2) After each factual "
    "claim, cite the source like [PMID 12345678]. (3) If the passages do "
    "not contain the answer, say exactly: 'The retrieved literature does "
    "not cover this.' (4) Be concise and specific: report numbers "
    "(hazard ratios, event rates, sample sizes) when the passages give them."
)


def load_retrieval(chunks_path, index_path, meta_path):
    from sentence_transformers import SentenceTransformer
    import faiss

    meta = json.load(open(meta_path, encoding="utf-8"))
    by_id = {}
    for line in open(chunks_path, encoding="utf-8"):
        c = json.loads(line)
        by_id[c["chunk_id"]] = c
    index = faiss.read_index(index_path)
    embedder = SentenceTransformer(meta["model"])
    return embedder, index, meta, by_id


def retrieve(embedder, index, meta, by_id, query, k):
    import numpy as np

    q = embedder.encode([QUERY_PREFIX + query], normalize_embeddings=True)
    q = np.asarray(q, dtype=np.float32)
    scores, rows = index.search(q, k)
    hits = []
    for s, r in zip(scores[0], rows[0]):
        cid = meta["chunk_ids"][int(r)]
        hits.append({"score": float(s), "chunk": by_id[cid]})
    return hits


def load_llm(model_id):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit(
            "No NVIDIA GPU detected by torch. Generation needs CUDA; "
            "check `nvidia-smi` and that torch was installed with CUDA support."
        )
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / 1e9
    print(f"GPU: {props.name}, VRAM {vram_gb:.1f} GB")

    if vram_gb >= 15:
        print("loading model in bf16 (~15 GB)...")
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="cuda"
        )
    elif vram_gb >= 8:
        print("VRAM < 15 GB: loading model in 4-bit NF4 (~5.5 GB)...")
        from transformers import BitsAndBytesConfig

        cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=cfg, device_map="cuda"
        )
    else:
        raise SystemExit(
            f"VRAM is {vram_gb:.1f} GB, too small for a 7B model. "
            "Re-run with --model Qwen/Qwen2.5-3B-Instruct."
        )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    return model, tokenizer


def build_messages(question, hits):
    passages = []
    for i, h in enumerate(hits, 1):
        c = h["chunk"]
        passages.append(
            f"[{i}] (PMID {c['pmid']}) {c['title']}\n{c['text']}"
        )
    user = (
        "Passages:\n\n"
        + "\n\n".join(passages)
        + f"\n\nQuestion: {question}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def generate(model, tokenizer, messages, max_new_tokens=512):
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def answer(embedder, index, meta, by_id, model, tokenizer, question, k):
    hits = retrieve(embedder, index, meta, by_id, question, k)
    messages = build_messages(question, hits)
    reply = generate(model, tokenizer, messages)
    print(f"\nQ: {question}\n")
    print(reply)
    print("\n--- sources retrieved ---")
    for i, h in enumerate(hits, 1):
        c = h["chunk"]
        print(f"[{i}] score={h['score']:.3f}  PMID {c['pmid']}  {c['title']}")
    print()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="data/chunks.jsonl")
    ap.add_argument("--index", default="data/index.faiss")
    ap.add_argument("--meta", default="data/index_meta.json")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--q", default=None, help="single question (skip interactive loop)")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    embedder, index, meta, by_id = load_retrieval(
        args.chunks, args.index, args.meta
    )
    print(f"index ready: {meta['count']} chunks")
    model, tokenizer = load_llm(args.model)

    if args.q:
        answer(embedder, index, meta, by_id, model, tokenizer, args.q, args.k)
        return

    print("type a question (empty line quits):")
    while True:
        try:
            query = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            break
        answer(embedder, index, meta, by_id, model, tokenizer, query, args.k)


if __name__ == "__main__":
    main()
