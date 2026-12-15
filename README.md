# piquito-server

piquito-server is a speech-to-text server that speaks OpenAI's transcription
API (`POST /v1/audio/transcriptions`), so a program written for OpenAI's
API can transcribe on your own machine instead. It runs the speech
recognizers that Piquito runs, through libpiquito, on the CPU, with no
network needed (`--gpu` uses a Vulkan GPU on Linux instead). Each answer
carries the transcript that libpiquito's command-line program, `piquito-c`,
gives the same recording, and its JSON is piquito-c's byte for byte.

It is free and open source, under the MIT license, and runs on Linux and
macOS.

## Build

It builds against a libpiquito 1.x tree beside it:

```sh
git clone https://github.com/peterheb/libpiquito
git clone https://github.com/peterheb/piquito-server
make -C libpiquito libpiquito.a
cd piquito-server && cargo build --release      # PIQUITO_DIR=... for a tree elsewhere
```

Or run it in Docker, as DOCKER.md describes.

## Run

Fetch a model and serve it:

```sh
curl -fL -o cohere-transcribe-2.0-nano.pkf \
    https://models.piquito.net/964822bbf938/cohere-transcribe-2.0-nano.pkf
target/release/piquito-server -m cohere-transcribe-2.0-nano.pkf -t 8
curl -s -F file=@talk.wav localhost:8000/v1/audio/transcriptions
```

`-m` may be given more than once to serve several models, and `-t` sets how
many threads it uses. `--help` lists the rest. The server listens on
127.0.0.1:8000 unless `-l` says otherwise, and `--api-key` requires a key.

## The API

- `POST /v1/audio/transcriptions` takes OpenAI's form: `file`, `model`,
  `language`, `response_format` (`json`, `text`, `srt`, `vtt`,
  `verbose_json`, or `piquito_json` for Piquito's own JSON with every word's
  time), `timestamp_granularities[]` and `stream`.
- `GET /v1/models` lists the models it serves.
- `POST /v1/audio/vad` gives the stretches of speech in a recording.
- `/health`, `/ping`, `/version` and `/metrics` (Prometheus) are for
  monitoring.

WAV and AIFF are read directly. Other formats need an ffmpeg, given with
`--ffmpeg PATH`. With OpenAI's Python client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="KEY")
with open("talk.wav", "rb") as f:
    print(client.audio.transcriptions.create(model="cohere-transcribe-2.0-nano", file=f).text)
```

## Models

https://piquito.net/docs/models lists every model with its SHA-256.

| model                       | file                              | languages                                        |
| --------------------------- | --------------------------------- | ------------------------------------------------ |
| Cohere Transcribe 2 nano    | cohere-transcribe-2.0-nano.pkf    | 14, Chinese, Japanese, Korean, Arabic among them |
| Cohere Transcribe 2 (2B)    | cohere-transcribe-2.0.pkf         | the same 14, more accurate and slower            |
| Parakeet Ultra              | parakeet-ultra.pkf                | 24 European languages                            |
| Parakeet TDT 0.6B v2 and v3 | parakeet-tdt-0.6b-v2.pkf, -v3.pkf | English (v2), 24 European languages (v3)         |

Start with nano, or Parakeet Ultra for a European language nano does not
cover. Tell a Cohere model the language with the request's `language`
field; Parakeet finds the language itself.

## More

- [AGENT_NOTES.md](AGENT_NOTES.md): how the server works and the
  measurements behind its defaults, for contributors and agents.
- [DOCKER.md](DOCKER.md): running it in a container.

## Contributing

Much of Piquito's code is written with AI coding tools, but the product is
designed and curated by people. We welcome careful contributions in the
spirit of the product: please read the
[contributor guidelines](CONTRIBUTING.md) first.

## License

The code is MIT (LICENSE). Each model file has its own licence: Cohere
Transcribe 2 is Cohere's, under Apache-2.0; Parakeet Ultra and Parakeet v2
and v3 are under CC-BY-4.0.
