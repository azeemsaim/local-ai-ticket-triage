# Local AI Ticket Triage

A Python CLI that suggests one of four queues for a bundled fictional support ticket. A technician can review the suggestion before taking action.

## Architecture

```mermaid
flowchart LR
    T[Fictional ticket] --> O[Ollama on loopback]
    T --> F[Saved response fixture]
    O --> V[Strict category validation]
    F --> V
    V --> H[Human review]
```

## Implementation and demonstration

Requires Python 3.11+. The fixture is useful for teaching the response contract without a model. The optional model path uses an installed Ollama model and requests a JSON-schema response.

```sh
python3 triage.py printer
python3 -m unittest discover -v
# With Ollama running and this model already installed
python3 triage.py printer --model llama3:latest
```

A valid example emits `{"category": "printing", "source": "ollama", "review_required": true}`. Fixture mode emits `"source":"fixture"`. A malformed prediction exits with a handoff for manual review.

## Testing and security

Five local tests cover valid and invalid output, the loopback request contract and a missing response. A smoke run on 6 December 2026 with Python 3.12.4 and installed `llama3:latest` used `python3 triage.py printer --model llama3:latest` and returned `{"category": "printing", "source": "ollama", "review_required": true}`. The client requests a fixed loopback endpoint, disables HTTP proxies and redirects, sends only bundled tickets and exposes no action tools. The loopback client cannot control whether the daemon forwards a model request. Disable cloud features on the daemon or use fixture mode, and use an installed local model.

## Limits and lessons

This is one observed model result. The category allowlist checks output structure, and classification can still be wrong even when structure is valid. The demo includes no accuracy benchmark, ticket system integration or real ticket intake. A deterministic fixture and a real model smoke test answer different questions about the system.

## Implementation note

The CLI and tests were prepared with AI assistance for this portfolio lab. The fixtures are fictional and the command accepts only bundled tickets.

[Ollama chat API reference](https://docs.ollama.com/api/chat) · [Ollama cloud settings](https://docs.ollama.com/faq)
