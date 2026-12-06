import argparse
import random
import sys

import cupy as cp
import numpy as np
import tokenizer
from gpt import GPT

import chainermin


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    cp.random.seed(seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", type=str)
    parser.add_argument("--weights", type=str, default="best_gpt_params.npz")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--repeat-last-n", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # モデル設定 (学習時と同じハイパーパラメータ)
    num_layers = 24
    num_heads = 16
    context_length = 1024
    embd_size = 1024

    set_random_seed(args.seed)

    tok = tokenizer.SentencePieceTokenizer("ja_unigram_32768.model")
    model = GPT(
        vocab_size=tok.vocab_size,
        context_length=context_length,
        num_layers=num_layers,
        num_heads=num_heads,
        embd_size=embd_size,
    )
    model.to_dtype(chainermin.bfloat16)
    model.to_gpu()
    model.load_npz(args.weights)

    prompt = model.xp.array(tok.encode(args.prompt), dtype=np.int32)

    sys.stdout.write(f"[Prompt]     : {args.prompt}\n")
    sys.stdout.write("[Generated]  : ")
    sys.stdout.flush()

    prev_text = ""
    generated_ids = []
    for next_tok in model.generate_stream(
        start_tokens=prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        repeat_last_n=args.repeat_last_n,
    ):
        generated_ids.append(next_tok)
        decoded_text = tok.decode(generated_ids)
        if not decoded_text.endswith("\ufffd"):
            sys.stdout.write(decoded_text[len(prev_text) :])
            sys.stdout.flush()
            prev_text = decoded_text

    sys.stdout.write("\n")
    sys.stdout.flush()
