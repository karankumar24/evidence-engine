# Contributing

Thanks for looking. evidence-engine tells people whether a paper backs a sentence, and it can sound sure when it is wrong, so the bar for a change is that it doesn't make the verdicts look more trustworthy than they are.

## Running the tests

You need [uv](https://docs.astral.sh/uv/) and libmagic (`brew install libmagic` on macOS, `apt install libmagic1` on Debian or Ubuntu).

```
uv sync
uv run ruff check src tests
uv run pytest
```

`pytest` skips tests marked `live`, which call a real LLM endpoint and need `GEMINI_API_KEY` and network. Run them on purpose with `uv run pytest -m live`. CI runs ruff and `pytest` on Python 3.13.

To run the app itself, follow the README.

## What fits

- A claim it got wrong, with the paper, the sentence and the passage it showed. These matter most.
- A parsing failure on a real PDF or DOCX.
- Something in [CHALLENGES.md](CHALLENGES.md) you want to take on. Open an issue first so we don't both do it.
- A clearer message or explanation in the interface.

## What doesn't

- Hiding uncertainty. A verdict the model isn't sure about should say so.
- Sending papers or claims to a new service. Today only the optional Explain button leaves the machine.
- New dependencies without a reason. The models are already large.

## Style

Match what is there. Comments say why, in a line or two. A change to behaviour comes with a test. Keep user-facing text plain.

## Security

If you find a way to read or write files you shouldn't, or run code through an upload, please report it privately. [SECURITY.md](SECURITY.md) says how.
