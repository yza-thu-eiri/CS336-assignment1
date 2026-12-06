# Assignment 1 — Tokenizer

Spring 2026 handout v26.0.3, §2.6, pp. 11–12. Follow AGENTS.md. This is an interface reference, not an implementation or algorithm design.

## Official interface

| Method (from handout) | Required behavior |
| --- | --- |
| `__init__(self, vocab, merges, special_tokens=None)` | Construct a tokenizer from `dict[int, bytes]`, `list[tuple[bytes, bytes]]`, and optional `list[str]`. Append supplied special tokens absent from the vocabulary. |
| `from_files(cls, vocab_filepath, merges_filepath, special_tokens=None)` | Class method returning a tokenizer from the learner's serialized vocabulary and merges. |
| `encode(self, text: str) -> list[int]` | Encode text into token IDs. |
| `encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]` | Lazily yield IDs from an iterable of strings. |
| `decode(self, ids: list[int]) -> str` | Decode IDs to text. |

## First step: constructor

Create the Tokenizer class yourself. Decide what state it should maintain. The vocabulary and merges are already available from BPE training; the order of merges and existing token IDs must retain their meanings. Check the constructor on the handout's `the cat ate` example, first without special tokens, then with an existing and a new special token. No encoding or decoding implementation is necessary for this first check.

## Repository entry points

- `cs336_basics/tokenizer.py`: existing BPE training implementation; leave training unchanged.
- `tests/adapters.py`: existing official `get_tokenizer` entry point; currently raises `NotImplementedError`.
- `tests/test_tokenizer.py`: existing official tests, to use after implementing the relevant methods and adapter.
- Official full tokenizer test command: `uv run pytest tests/test_tokenizer.py`.

All assignment Python code, including the choice of internal data structures, is left to the learner. No tests or training code are modified by this note.
