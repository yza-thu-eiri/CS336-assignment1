"""Chapter 6: AI-assisted self-study decoding; not a formal submission."""
import argparse
import math

import torch

from cs336_basics.chapter3.m06_softmax import softmax
from cs336_basics.chapter3.m10_transformer_lm import TransformerLM
from cs336_basics.tokenizer import Tokenizer


def sample_next_token(logits, temperature=1.0, sampling="top-p", top_p=0.9):
    # logits: (vocab_size,)
    if sampling == "greedy":
        return logits.argmax().item()

    probs = softmax(logits / temperature, dim=-1)

    if sampling == "top-p" and top_p < 1.0:
        # Both tensors have shape (vocab_size,).
        sorted_probs, sorted_ids = torch.sort(probs, descending=True)
        cumulative = sorted_probs.cumsum(dim=-1)

        # Keep tokens whose cumulative probability BEFORE them is below p.
        # This includes the token that first reaches or exceeds p.
        preceding = torch.cat((torch.zeros_like(cumulative[:1]), cumulative[:-1]))
        keep = preceding < top_p
        kept_probs = sorted_probs * keep
        kept_probs = kept_probs / kept_probs.sum()

        # Sample in sorted space, then map back to the original vocabulary ID.
        sampled_rank = torch.multinomial(kept_probs, num_samples=1)
        return sorted_ids[sampled_rank].item()

    return torch.multinomial(probs, num_samples=1).item()


@torch.no_grad()
def decode(
    model, prompt_ids, eos_id, max_new_tokens=256,
    temperature=1.0, sampling="top-p", top_p=0.9,
):
    """Return only the generated continuation IDs, including EOS if sampled."""
    if not prompt_ids:
        raise ValueError("Prompt must contain at least one token")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if sampling not in ("greedy", "full", "top-p"):
        raise ValueError("Unknown sampling mode")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    ids = list(prompt_ids)
    generated = []
    try:
        for _ in range(max_new_tokens):
            # Recompute the latest context window; no KV cache.
            context = ids[-model.max_seq_len:]
            x = torch.tensor([context], dtype=torch.long, device=device)
            logits = model(x)[0, -1, :]
            token_id = sample_next_token(logits, temperature, sampling, top_p)
            ids.append(token_id)
            generated.append(token_id)
            if token_id == eos_id:
                break
    finally:
        model.train(was_training)
    return generated


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--merges", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--device", default="cuda:0")

    # Must match the trained checkpoint, not the sampling configuration.
    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--d-ff", type=int, default=1344)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--rope-theta", type=float, default=10000.0)

    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--sampling", choices=["greedy", "full", "top-p"], default="top-p")
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    return parser.parse_args()


def main():
    args = parse_args()
    eos = "<|endoftext|>"
    # Tokenizer.from_files expects the trusted local pickle files from Chapter 2.
    tokenizer = Tokenizer.from_files(args.vocab, args.merges, special_tokens=[eos])
    if len(tokenizer.vocab) != args.vocab_size:
        raise ValueError("Tokenizer vocabulary size does not match --vocab-size")
    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
    )
    # Only model state is needed for inference; no optimizer is constructed.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.to(args.device)

    generated = decode(
        model, tokenizer.encode(args.prompt),
        eos_id=tokenizer.reverse_vocab[eos.encode("utf-8")],
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        sampling=args.sampling,
        top_p=args.top_p,
    )
    print(tokenizer.decode(generated))


if __name__ == "__main__":
    main()
