# scene-rag

Ask questions about a video library and get answers that cite the scenes they came from.

scene-rag cuts media into scenes, describes each scene's keyframes with a vision model,
transcribes its audio and indexes the result for semantic search. Clients can search for the
scene spans relevant to a question, or ask for a cited answer, which is refused when no source
is close enough. Results are limited to what the caller's entitlements allow. An offline
evaluation service measures what is served and decides whether a new version may be promoted.

All models run locally: no external API is called at query time.

## Architecture

There are three independently built services, and each reaches another only through its
published API, never through its stores. Extraction and retrieval keep separate databases on one
MongoDB server, retrieval's vectors live in Qdrant, and evaluation stores runs and verdicts as
files.

```mermaid
flowchart LR
    media[/Media files/] --> ingestion

    subgraph extraction
        ingestion --> segmentation --> enrichment
        enrichment --> sceneapi[scene-api]
    end

    subgraph retrieval
        chunking --> embedding
        embedding --> queryapi[query-api]
    end

    subgraph evaluation
        run --> compare
    end

    sceneapi -->|HTTP| chunking
    sceneapi -->|scene records, keyframes| queryapi
    queryapi -->|HTTP| run
    queryapi -->|HTTP, MCP| clients([Clients])
```

| Service | Component | What it does |
|---|---|---|
| [`extraction`](extraction/README.md) | `ingestion` | Discovers media and registers content-hashed asset versions with their entitlements. |
| | `segmentation` | Cuts scenes (PySceneDetect) and renders keyframes and audio clips (ffmpeg). |
| | `enrichment` | Describes keyframes (`qwen2.5vl:3b` on Ollama) and transcribes audio (faster-whisper). |
| | `scene-api` | Read-only HTTP API over scene records; the only way other services read media data. |
| [`retrieval`](retrieval/README.md) | `chunking` | Turns enriched scenes into chunks, one per scene by default. |
| | `embedding` | Embeds chunks (`embeddinggemma` on Ollama) into Qdrant. |
| | `query-api` | Search and cited answers (`qwen2.5:3b` on Ollama) over HTTP and MCP. |
| [`evaluation`](evaluation/README.md) | `run` | Scores query-api against a versioned dataset: retrieval quality, leakage, citations, refusals, latency. |
| | `compare` | Compares a candidate run with a baseline and decides the promotion gate. |

### Design principles

- **Pending work is derived, not flagged.** Each pipeline worker polls, subtracts what is already
  done under its fingerprint from its input, and processes the rest, so a rerun repeats nothing.
- **Outputs are fingerprinted.** A fingerprint covers the hyperparameters, the modules that define
  the output and, where a model is involved, its digest. Changing one produces new outputs next
  to the old ones; changing a timeout or a worker count reprocesses nothing.
- **Contracts are explicit.** Each service commits the schemas it publishes under
  `contracts/published/`, pinned by contract tests.
- **Runs are traceable.** Answers name the query config, fingerprints and collection they were
  served from, and evaluation runs record them.

## Quick start

Requires Docker with Compose. On an NVIDIA GPU host with the NVIDIA Container Toolkit, add
`-f compose.yaml -f compose.gpu.yaml` after `docker compose` to run Ollama on the GPU.

```sh
cp some-video.mp4 extraction/data/media/
docker compose up --build -d                  # the first start downloads the models
docker compose logs -f enrichment embedding   # follow the pipeline; CPU inference is slow

curl -s -X POST localhost:8081/answer -H 'Content-Type: application/json' \
  -H 'X-Scene-Rag-Entitlements: public' -d '{"question": "what is shown?", "top_k": 3}'
```

To evaluate what is served (the bundled example dataset shows the format but matches no real
media, so label your own for a meaningful run):

```sh
docker compose run --rm evaluation run --dataset /datasets/example/1.0.0.jsonl
docker compose run --rm evaluation compare --candidate run-<id> --baseline run-<id>
```

## Limitations

There is no authentication yet. query-api trusts the `X-Scene-Rag-Entitlements` header, so
Compose publishes it on loopback only; put a gateway that asserts the header in front of it before
exposing it. Compose publishes scene-api on all host interfaces, and it does not filter by
entitlement, so keep that port firewalled on a shared network.

See each service's README for setup, configuration and what is deferred.

## License

[MIT](LICENSE)
