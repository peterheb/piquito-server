# piquito-server: design and measurements

This file is for agents and contributors: how the server works, why, and
the measurements behind its defaults. README.md is the short version.

piquito-server serves OpenAI's speech-to-text API
(`POST /v1/audio/transcriptions`) over libpiquito, the library behind
Piquito, with the recognizers Piquito runs: Cohere Transcribe 2 (nano and
the 2B) and Parakeet (Ultra, and TDT 0.6B v2 and v3). It is meant for a
machine with other work to do, such as an LLM beside it: the server takes
the share of the cores it is given, and its requests share that. Each
answer is the transcript `piquito-c` gives the same recording, its `--json`
byte for byte and its text in OpenAI's formats.

Most measurements below were taken with Parakeet v2 on pktito-server 0.9.6
to 0.9.8 against libpktito 0.9.x, and each gives its date. libpiquito 1.0
changed the interface and the kernels but not how the server deals jobs to
workers, so the shapes of those results hold while their speeds are the
older library's. Figures taken on 1.0.0-rc.1 say so.

## Build

The server needs libpiquito 1.x. build.rs reads `PIQUITO_VERSION` from the
tree's core/piquito.h and refuses another major version, whose structs of
the same names would link and be read wrong.

```sh
cd libpiquito && make libpiquito.a
cd ../piquito-server && cargo build --release       # PIQUITO_DIR=... for a tree not at ../libpiquito
```

src/ffi.rs mirrors core/piquito.h's structs field for field. tests/layout.rs
asserts each struct's size and each field's offset, as Rust lays them out,
in a C file compiled against the header, so a field the header adds, drops
or moves fails the tests instead of corrupting what the server reads.

- **Apple silicon:** libpiquito's neon-sme backend (M4 and later) calls
  compiler-rt's SME routines, `__arm_tpidr2_save` among them, which rustc's
  link leaves out. build.rs links `libclang_rt.osx.a` from the runtime
  folder of `$CC` (or `cc`), as the Piquito app's build.rs does.
- **Metal and Core ML:** on Apple silicon with macOS 26's SDK, libpiquito
  1.2 builds its Metal encoders by default, and with `ANE=1` Core ML's.
  build.rs links the frameworks that the tree's build.opts calls for. The
  server has no option for the Neural Engine; it links a tree made with it.
- **Linux:** libpiquito builds its CUDA and Vulkan encoders (gpu/) by
  default and opens their libraries with `dlopen`, so build.rs links
  `-ldl`. `make CUDA=0 VULKAN=0 libpiquito.a` leaves them out.
- **Windows** is not supported: the WAV reader takes an upload through
  `fmemopen`, which Windows does not have.

DOCKER.md runs the server in a container. The image on GitHub's registry
(linux/amd64 and linux/arm64) is built by .github/workflows/image.yml,
against the libpiquito commit it names.

## Run

A model is one of libpiquito's `.pkf` files: https://piquito.net/docs/models
lists them on models.piquito.net with their SHA-256s.

| option               |                                                                                                                                                         |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `-m FILE.pkf`        | a recognizer's model to serve (repeatable); the first is the default                                                                                    |
| `-t N`               | total threads (default: one per core, and no more than a CPU quota such as Docker's `--cpus`, to the nearest CPU); a multiple of 4 gives every worker 4 |
| `-w N`               | workers, the threads dealt among them (default: one per 4 threads); a worker hears one chunk at a time                                                  |
| `-l ADDR`            | address to listen on (127.0.0.1:8000)                                                                                                                   |
| `--api-key KEY`      | require `Authorization: Bearer KEY` on the API, `/v1` (or `PIQUITO_API_KEY`)                                                                            |
| `--max-upload-mb MB` | largest upload (256)                                                                                                                                    |
| `--max-hours H`      | longest recording (4)                                                                                                                                   |
| `--max-requests N`   | most requests in progress (16); more get 503                                                                                                            |
| `--gpu`              | every model's encoder on a GPU, or the server does not start ("Where it runs")                                                                          |
| `--fast`             | libpiquito's fast mode, Parakeet's on the CPU: transcripts may differ slightly                                                                          |
| `--ffmpeg PATH`      | ffmpeg 6.0 or later, for formats other than WAV and AIFF ("Audio")                                                                                      |
| `--no-idle-release`  | hold the workers' buffers from the start and when idle ("When the server is idle")                                                                      |

As with piquito-c, the server exits 2 for a command line it could act on on
no machine, and 1 when it cannot start on this one. No option is accepted
and then ignored.

- **Exit 2:** an unknown option; `-t 0`; `-w` of 0 or more than the
  threads; `--max-requests 0`, `--max-upload-mb 0`, `--max-hours` of 0 or
  less; `--fast` with `--gpu`, or with a model that has no fast mode
  (Cohere's).
- **Exit 1:** a model that does not load, or is a diarizer's, an
  embedder's or a slim file (its only encoder an NPU's); an ffmpeg that
  does not run or is older than 6.0; an address that cannot be listened
  on; with `--gpu`, a model no GPU here runs.

`PIQUITO_API_KEY` is the one environment variable that spells an option,
since a key on the command line is visible to anyone who can list the
machine's processes. `RUST_LOG=debug` says more; at `info`, each request
logs its audio, its time and its speed.

## The models

The server serves recognizers, from their whole `.pkf` files. What a model
can be asked comes from libpiquito (`pk_model_caps`), never from its name:

|                                      | Cohere Transcribe 2 (nano, 2B)         | Parakeet (Ultra, v2, v3) |
| ------------------------------------ | -------------------------------------- | ------------------------ |
| the language                         | told the request's                     | writes the one it hears  |
| its chunks                           | 30 s (35 s at most)                    | 30.72 s                  |
| retry of speech it wrote nothing for | yes, with its aligner (nano's has one) | yes                      |
| context past a mid-sentence cut      | no                                     | yes                      |
| fast mode                            | no                                     | yes                      |

A request's `language` is normalized (`en-US` is `en`, `auto` none). The
request gets the model it names, or for another name (an OpenAI client's
`whisper-1`) the first model that writes that language, or the first of
all. The language must be one the model writes, or the request is a 400.

- **A Cohere model is told it**, as piquito-c's `--language` tells it.
  `pk_asr_check`'s refusal is a 400, and `piquito_json`'s `asked.language`
  records it.
- **A Parakeet model is not told it.** It is still the transcript's
  language, which sets the rules for its sentences and captions, and
  `asked.language` is null, as when piquito-c's `--language` chose the
  model. piquito-c refuses `--language` with an explicit Parakeet `-m`
  (exit 2). The server accepts both, since OpenAI clients send both as a
  matter of course.

`retry` and `context` default to the model's own (`pk_transcribe_defaults`);
true on a model without one (`context` on a Cohere model) is a 400.

### Where it runs

Every transcriber runs its encoder on the CPU unless `--gpu` is given. A
libpiquito transcriber starts in its auto mode, in which a build with CUDA
or Vulkan (the default on Linux) or Metal (on Apple silicon) takes a GPU
its probe finds faster. The CPU path is
the reference, the same transcript to the byte on every machine, and a GPU
gives one within about a word in a thousand of it (libpiquito's README, "The
models"). A server's transcripts should not change with the hardware it
lands on, so it calls `pk_asr_set_gpu(a, 0)` on every transcriber.

`--gpu` is the library's force mode (`pk_asr_set_gpu(a, 2)`), a GPU or
nothing. Before it listens, the server opens every model's GPU encoder
(`pk_asr_gpu_open`), and exits 1 with the library's reason if one does not
open: in a build without GPU support; in a container without the GPU's
driver; or with `PIQUITO_GPU=0`, which overrides every mode. A worker
whose transcriber cannot open its GPU counts as failed in `/health`. When
a GPU fails partway through a request, libpiquito drops it from that
transcriber and the CPU encodes the rest; the server then lets the
transcriber go, so that the next job makes one that opens the GPU again or
leaves the worker failed. This path has been checked only on macOS
with libpiquito 1.0, which had no Metal, where `--gpu` exits 1.

## How requests share the threads

The `-t` threads are dealt among `-w` workers, by default a worker for
every 4 threads, as libpiquito's lanes take a transcriber's threads. Where
they don't divide evenly, some workers get a thread more: 14 threads make 3
workers, of 5, 5 and 4. Each worker has a transcriber of its own for each
model, and the model itself is shared.

A request's work is a series of jobs:

- **The plan.** The upload is decoded, then Silero's VAD runs over it and
  the chunks are cut (`pk_steps_new`), on the worker that takes the job.
- **Its chunks.** Each chunk is a job, and so is each stretch libpiquito's
  retry hears again (`pk_steps_job`). Each is heard with `pk_asr_run` on
  whichever worker is free, with what the request asked of the model
  (`pk_ask`), and handed back with `pk_steps_put`.

A free worker takes the next job of the request whose turn it is, and that
request goes to the back. So requests share the workers a job, one chunk of
about 30 s, at a time: a short request sent behind long ones waits for one
chunk, and a request alone has every worker. Chunks finish in any order;
`pk_steps_take` hands them back in order, with the bits `pk_asr_transcribe`
gives. A recording's retries come one at a time, ahead of its next chunk,
from a budget of 20% of its length (libpiquito's core/transcribe.c,
`RETRY_SHARE`).

What this costs a request alone:

- **A recording of one chunk** is heard on one worker's threads.
- **With `-w 1`**, one worker with every thread, a one-chunk request goes
  as fast as through `piquito-c`, but a longer one is heard a chunk at a
  time, without the lanes, which ran AliceBench 1.22 times as fast on a
  9950X's 16 threads (libpiquito's core/piquito.h). With workers of 4
  threads, a long request's chunks spread over the workers much as
  `piquito-c`'s lanes take them.
- **The plan** runs on one worker while the others wait. Its VAD was about
  3.5% of a run, 0.007 s of 0.195 s on test.wav on a 9950X (libpiquito's
  backend/avx2/CLIMB.md, 2026-11-02).

### On a GB10

A DGX Spark's GB10 (10 Cortex-X925, 10 Cortex-A725), 2026-11-03, its LLM
stopped: `-t 20`, v2, libpktito 0.9.x's neon-sve backend, gcc 13.3.0.
AliceBench chapters 1 to 8 sent at once, two rounds each; x is the audio's
length over the batch's wall time:

| `-w` | threads each | 1 request | 2        | 4        | 8        | a 60 s request behind 4 chapters |
| ---- | ------------ | --------- | -------- | -------- | -------- | -------------------------------- |
| 1    | 20           | 117-122x  | 117x     | 125-127x | 119-126x | 4.13 s                           |
| 2    | 10           | 172-180x  | 178-182x | 180x     | 176x     | 2.98 s                           |
| 4    | 5            | 203-212x  | 212-215x | 218-220x | 220-221x | 2.27 s                           |
| 5    | 4            | 197-211x  | 211-218x | 211-215x | 215x     | 2.64 s                           |

Each row is level from 1 request to 8: requests at once cost nothing.
piquito-c heard chapters 1 to 4 at 201 to 218x on the same threads, and on
the X925s alone two workers of 5 took 4.06 to 4.17 s on chapter 2 against
piquito-c's 4.05 to 4.09 s. One worker with every thread is the slowest:
each pass waits on the A725s, and one 10-thread worker on the X925s took
4.60 s on chapter 2 against 5.93 s on all 20 cores. A request alone, warm,
best of 5:

| recording | chunks | `-w 1`  | `-w 4`  |
| --------- | ------ | ------- | ------- |
| 25 s      | 1      | 0.178 s | 0.223 s |
| 60 s      | 3      | 0.458 s | 0.308 s |
| 120 s     | 6      | 0.986 s | 0.544 s |

### Smaller workers

2026-11-06, pktito-server 0.9.6, v2, `-t` at the vCPUs. "Alone" is
AliceBench's 12 chapters one at a time (mean of 2 runs, within 1.7%); "a
30 s clip" is 12 clips from 300 s into each chapter (median of 24), one
chunk on one worker; "at once" is the chapters two for each worker at once,
at most 12, comparable only within a machine. Every answer was the same at
every `-w`.

| machine                      | threads a worker | alone  | a 30 s clip | at once |
| ---------------------------- | ---------------- | ------ | ----------- | ------- |
| c9g.4xlarge (Graviton5)      | 4                | 183.1x | 0.53 s      | 196.8x  |
|                              | 2                | 177.3x | 1.03 s      | 200.4x  |
|                              | 1                | 161.6x | 2.03 s      | 200.5x  |
| c8a.4xlarge (Zen 5)          | 4                | 330.8x | 0.29 s      | 356.2x  |
|                              | 2                | 333.0x | 0.53 s      | 387.3x  |
|                              | 1                | 329.0x | 0.88 s      | 407.9x  |
| c8i.4xlarge (Granite Rapids) | 4                | 197.1x | 0.27 s      | 207.1x  |
|                              | 2                | 203.1x | 0.47 s      | 216.9x  |
|                              | 1                | 206.0x | 0.82 s      | 223.8x  |
| GB10                         | 4                | 208.8x | 0.32 s      | 218.5x  |
|                              | 2                | 230.5x | 0.61 s      | 249.8x  |
|                              | 1                | 231.4x | 1.20 s      | 282.0x  |

A clip took 1.7 to 2.0 times as long at 2 threads a worker as at 4, and 3.0
to 3.9 times at 1. At once, smaller workers heard 2% to 14% more at 2
threads and 2% to 29% at 1. Alone, they ranged from 12% slower (c9g, 1
thread) to 10% faster (GB10). So the default is a worker for every 4
threads, which hears a one-chunk recording in about half the time of 2; a
server kept busy hears more with `-w` at half the threads, or all of them.

### Threads in fours

Give `-t` as a multiple of 4, so that every worker has 4 threads, the width
of libpiquito's lanes. On the same GB10, `tools/bench.py --passes 3
--at-once 4` (v2, AliceBench through ffmpeg 6.1.1, 8.94 hours of audio,
2026-11-04):

| `-t` | workers | speed  | a thread |
| ---- | ------- | ------ | -------- |
| 4    | 1 of 4  | 87.0x  | 21.8x    |
| 8    | 2 of 4  | 160.1x | 20.0x    |
| 12   | 3 of 4  | 197.2x | 16.4x    |

### Beside an LLM

2026-11-04, on one of three DGX Sparks serving GLM-5.3-Flash-NVFP4 together
(vLLM, tensor parallel over the three, so whatever slows one slows the
model), with the server on that Spark: workers of 4 threads, v2, not
pinned. The LLM had one stream, a fixed prompt and 512 tokens out; alone it
ran 23.1 to 23.6 engine steps a second, and each change is against that
session's runs alone. "Busy" is two requests at once, AliceBench chapters 1
and 2 over and over. Memory is the server's resident set, the model's 600
MB of page cache included.

| the server                  | runs | the LLM's change   | its speed                | its memory                                      |
| --------------------------- | ---- | ------------------ | ------------------------ | ----------------------------------------------- |
| idle                        | 3    | -0.4% to +1.3%     | no CPU used              | 28-30 MB before its first request, 641 MB after |
| a 10 s recording every 10 s | 2    | -0.2%, 0.0%        | 0.17 s a recording (60x) | 622-641 MB                                      |
| busy, `-t 2`                | 1    | 0.0%               | 37x                      | 842 MB at most                                  |
| busy, `-t 4`                | 3    | 0.0%, -0.9%, -1.4% | 66-70x                   | 857-896 MB at most                              |
| busy, `-t 8`                | 1    | -3.5%              | 124x                     | 945 MB at most                                  |
| busy, no `-t` (20 threads)  | 4    | -4.2% to -7.3%     | 149-153x                 | 1,093-1,117 MB at most                          |

- With no `-t`, the LLM's threads waited about 60 ms of every second for a
  core, about 2.7 ms of each 40 ms step, close to what its steps slowed by.
  At `-t 4` they waited no longer than alone.
- At 8 streams the LLM was as fast beside the server at `-t 8` to `16` as
  alone.
- Earlier that day the LLM at 1 stream lost 15% to 17% in 11 of 16 runs
  beside a busy server, pinned or not, and why was never found. Pinned to
  one cluster, the server's workers mixed X925s and A725s and ran at 116x
  against 161x unpinned.

So beside an LLM, give the server a few cores (`-t 4` cost it 1.4% at most
here and heard 66-70x), don't pin it, and under a CPU mask set `-t` as well,
though libpiquito counts only the cores in the mask. Measure your own. A
systemd unit for that, with the request limits from Memory:

```ini
[Unit]
Description=piquito-server: speech to text on the CPU
After=network.target

[Service]
ExecStart=/usr/local/bin/piquito-server -m /srv/piquito/cohere-transcribe-2.0-nano.pkf -t 4 \
    --max-requests 4 --max-hours 1 --max-upload-mb 128 -l 127.0.0.1:8000
DynamicUser=yes
MemoryMax=3G
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

The model's file (502 MB for nano), its workers' memory and a few MB a
request keep the server near 1 GB; the requests' 1.4 GB of uploads and
samples are scratch files on disk, in the unit's own /var/tmp. Past 3 GB,
`MemoryMax=` stops the server, not the LLM.

## Memory

- **The model** is mapped read-only and shared by every worker: page cache
  the kernel can drop and read back. The files are 502 MB for nano, 2,225
  MB for the 2B, 648 MB for Ultra and v3, and 624 MB for v2.
- **Each worker's transcriber** is what the encoder and decoder work in.
  A worker makes it for its first job and lets it go once the server has
  held no request for 30 s. For v2 at 4 threads it was 50 to 70 MB
  (libpktito 0.9.x).
- **Each request** holds a stretch of its samples at a time, about 2 MB a
  chunk. Its upload and samples are scratch files on disk.
- **Each worker's ffmpeg**, while it decodes: 512 MiB at most (macOS
  refuses the limit), 60 MB for an hour of AAC.

On the M4 Pro (8 P and 4 E cores, macOS, in use while measuring) with libpktito
1.0.0-rc.1, `-t 8` (2 workers of 4), AliceBench chapter 1 (640.5 s) sent
twice, one at a time, 2026-12-13:

| model | resident at most, the model's pages included | its own at most (peak footprint) | speed      |
| ----- | -------------------------------------------- | -------------------------------- | ---------- |
| nano  | 802 MB                                       | 297 MB                           | 224x, 228x |
| v2    | 831 MB                                       | 204 MB                           | 193x, 193x |

On a GB10 with libpktito 0.9.x (v2, workers of 4, chapters 1 and 2 over and
over), the server's own memory was 251 MB at `-t 8` a request at a time, 297
MB two at a time, and 433 MB at `-t 16` two at a time. Through 10,000
requests on a 9950X (`-t 16 -w 4`, 8 at once, recordings of 5 to 60 s in
every format, uploads that are not audio, clients that hang up), its
resident memory stayed between 878 and 895 MB.

An upload is written to a scratch file as it comes in. A WAV or AIFF is
read from there a stretch at a time, as piquito-c reads a file
(`pk_wav_seekable`); anything else goes through ffmpeg, whose samples,
resampled to 16 kHz, go to a second scratch file, 230 MB an hour. A file's
pages are page cache, which the kernel writes back and lets go of as memory
runs short, where the same bytes in the server's memory could only be
swapped. The files go in TMPDIR, else /var/tmp, else /tmp, the first the
server can write to, which it logs; it warns if that is a tmpfs. They have
no names, and go when their request does or the server stops.

A request holds one of `--max-requests` slots from before its upload is
read until it is done, so the requests hold at most about `--max-requests`
× (`--max-upload-mb` + 230 MB × `--max-hours`) of disk: 19 GB at the
defaults. An hour of MP3, of AAC in an MP4 indexed at its end, and of WAV
(635 MB) each peaked at 726 MB resident through 2 workers of 4, against 941
to 943 MB with the upload and samples in memory, the transcripts the same
(Ryzen 7 7735HS, v2, ffmpeg 9.0.2, libpktito 0.9.x, 2026-11-17).

### When the server is idle

Once the server has held no request for 30 s, each worker frees its
transcribers, joins their threads, and has glibc give back what was freed
(`malloc_trim`); the next job makes them again. `--no-idle-release` keeps
them, and makes them at the start, each hearing silence as long as its
model's longest chunk so that its buffers are written, and so the process's.
The server then holds the same memory idle and busy, which suits memory
shared and tight, as beside an LLM on a DGX Spark. On a 9950X at `-t 16`,
v2, libpktito 0.9.x (2026-11-17), that was 181 MB (RssAnon) at the start
and 210 MB after four 60 s requests, listening 325 ms after launch; by
default the server held 6 MB at the start, 205 MB after those requests, and
24 MB 36 s later, listening at 14 ms.

On a Ryzen 7 7735HS (8 cores), v2, libpktito 0.9.x, 2026-11-17: the
server's own memory after a 60 s recording with the transcribers held and
let go, and what making them again added to the next request (median of
11):

| `-t`, `-w`    | workers | held   | let go | 25 s clip             | 60 s clip             |
| ------------- | ------- | ------ | ------ | --------------------- | --------------------- |
| `-t 4`        | 1 of 4  | 64 MB  | 13 MB  | 0.69 s, +6 ms (0.9%)  | 1.78 s, +7 ms (0.4%)  |
| `-t 8`        | 2 of 4  | 118 MB | 15 MB  |                       |                       |
| `-t 16`       | 4 of 4  | 185 MB | 54 MB  | 0.69 s, +5 ms (0.7%)  | 1.05 s, within noise  |
| `-t 16 -w 8`  | 8 of 2  | 182 MB | 64 MB  |                       |                       |
| `-t 16 -w 16` | 16 of 1 | 202 MB | 86 MB  | 2.53 s, +26 ms (1.0%) | 3.23 s, +13 ms (0.4%) |

Making them again costs 1% of a request at most, so 30 s is enough to keep
them through a client's requests seconds apart. The machine waking cost
more: a request after 0.6 s idle took 120 ms longer, after 3 s 300 ms,
whether or not anything was let go. Idle, the model's mapping was 610 MB of
clean file pages (smaps), which the kernel can drop like page cache.

## The API

`POST /v1/audio/transcriptions` takes a multipart form:

- `file`: the recording ("Audio", below).
- `model`: a name from `GET /v1/models`. Another name (an OpenAI client's
  `whisper-1`) gets the first model that writes `language`, or the first.
- `language`: ISO 639-1 (`en`); a locale (`en-US`) is its language, and
  `auto` is none. A model that does not write it is a 400; a Cohere model
  is told it ("The models").
- `response_format`: `json` (the default), `text`, `srt`, `vtt`,
  `verbose_json` or `piquito_json`. `srt`, `vtt` and `verbose_json` are a
  400 on a model whose words have no times of their own (one that needs an
  aligner, which the server does not load).
- `timestamp_granularities[]`: with `verbose_json`, `segment` (the
  default), `word`, or both.
- `stream`: `true` sends server-sent events, OpenAI's
  `transcript.text.delta` for the sentences each chunk ends (a sentence
  that runs on waits for the chunk that ends it), then
  `transcript.text.done`.
- `retry`, `context`: Piquito's own, each the model's by default. `false`
  is piquito-c's `--no-retry` or `--no-context`; `true` on a model without
  it is a 400.
- `prompt`, `temperature`: read and left, since no model here takes words
  to expect or samples its output.

**Audio.** WAV and AIFF go through libpiquito's own reader and resampler,
any rate and channel count brought to 16 kHz mono, as in piquito-c: a
stereo 22.05 kHz WAV gives piquito-c's `piquito_json` bytes (tests/api.rs).
Anything else is read only through the ffmpeg given with `--ffmpeg PATH`,
6.0 or later, and is a 400 that says so without one. The server looks for
no ffmpeg on PATH and updates none: its build, codecs and fixes are the
admin's.

Each upload gets an ffmpeg of its own (src/ffmpeg.rs), with only what
decoding needs, so that what a damaged file does to it stays there:

- its scratch file as standard input, read through ffmpeg's `fd:` protocol
  alone, so that it opens no path and no address;
- no environment, so not the API key, and no descriptors but its three,
  whose files are mode 0, so that no other process of the server's user
  can open them through /proc;
- 512 MiB of memory (RLIMIT_DATA; macOS refuses it), 60 s of CPU and 120 s
  more an hour of `--max-hours`, no file written, no core, one thread;
- stopped when the audio passes `--max-hours`, when it writes nothing for
  30 s, or when it has run for twice its CPU seconds.

It writes the first audio stream as float WAV to a pipe, which libpiquito's
reader resamples into a scratch file: a FLAC of test.wav gives test.wav's
`piquito_json` byte for byte (tests/api.rs). Its arguments are options
ffmpeg has long had, so it can be updated apart from the server:
`-nostdin -hide_banner -loglevel error -threads 1 -protocol_whitelist fd -i
fd: -map 0:a:0 -c:a pcm_f32le -f wav pipe:1`.

An ffmpeg that a crafted upload took over would still run as the server's
user, on its network: in Docker, a stand-in for one reached the server's
port (2026-11-04). Where a process may trace others of its user (Yama's
ptrace_scope 0), it could read another ffmpeg's memory, unless the server's
user can run ffmpeg's file but not read it, as DOCKER.md's `chmod 711`
makes it: Linux runs such a program not dumpable, its /proc entries root's.
The key keeps uploads to the clients that have it.

Decoding is out of the server's process because a decoder in it is a risk
to every request: symphonia 0.5.5 panicked on 17,713 of 74,301 damaged
files and took 4 to 16 GB on others of 53 KB (fuzzed 2026-11-04). Of the
16,433 inputs that fuzz kept, this server with ffmpeg 8.0.1 heard 4,876 and
refused 11,557 with a 400 giving ffmpeg's reason, with no 500, no dropped
connection, none over 0.3 s and 659 MB at most.

**The formats.** Each is built from the words libpiquito gives a chunk
(`pk_twords`), never from tokens, which have no times of their own in a
Cohere model. A word ends no later than its chunk or the next word's start.

- `json` is `{"text": ...}`: the sentences `pk_sentences` finds, which
  piquito-c prints a line each, joined by spaces. `text` is that and a
  newline.
- `srt` and `vtt` are piquito-c's `--srt` and `--vtt`: `pk_captions`' cues,
  one or two lines of 42 characters (16 full-width in Japanese and Korean,
  18 in Chinese).
- `verbose_json` is OpenAI's `task`, `language` (its English name),
  `duration`, `text`, and `segments`, `words` or both. A segment is a
  sentence (`id`, `start`, `end`, `text`, `tokens`), from its first word's
  start to its last word's end, its tokens its words'. A word is `word`,
  `start`, `end`. Whisper's `avg_logprob`, `compression_ratio`,
  `no_speech_prob`, `seek` and `temperature` are left out, since no model
  here has anything they measure.
- `piquito_json` is piquito-c's `--json`, the document `piquito/1`
  (libpiquito's docs/API-1.0.md), byte for byte: the engine's version; the
  model's name, file digest and family; the file's name (the upload's, or
  `-`) and length; `asked`, what shaped the transcript; the language;
  what the times are multiples of; `segments`, the sentences with their
  words; `captions`, the cues with their lines; `marks`, where the model
  likely failed (`pk_marks`); and `chunks`, what the recording was cut
  into, each with its tokens, a token's `piece` of text, or its `bytes` in
  hex where it is part of a character. Times are seconds to the
  millisecond.

**The other endpoints.** `POST /v1/audio/vad` takes `file` (and `model`,
for its VAD) and answers with piquito-c `segments`' speech in seconds:
`{"duration": 60.0, "segments": [{"start": 0.002, "end": 2.046}, ...]}`
for test.wav. `GET /v1/models` and `GET /v1/models/{id}` are OpenAI's, with
`owned_by` the model file's credit (`Cohere`, `NVIDIA`).

**Connections.** A client has 30 s to send a request's line and headers,
from when it connects or from its last answer. An upload with no bytes for
30 s is answered 408 and its slot given back. A request takes its slot
before its upload is read, so a full server answers 503 before the file is
sent, and the client's bytes are then read until it closes (30 s at most),
so that a client that sends its whole file before reading still gets the
503 instead of a reset. A job that fails inside the server answers its own
request with a 500, and its worker goes on.

**Errors** are OpenAI's, `{"error": {"message", "type", "param", "code"}}`:
400 for a form or upload the server cannot take or a model cannot do, 401
for no key or the wrong one, 404 for a model the server does not have, 408
for an upload that stopped, 413 for one over `--max-upload-mb`, 500 for a
job that failed inside (the log says why), and 503 when every slot is
taken.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="KEY")
with open("talk.wav", "rb") as f:
    print(client.audio.transcriptions.create(model="cohere-transcribe-2.0-nano", file=f).text)
```

## Monitoring

The key is the API's, `/v1`. These four need none, like vLLM's and SGLang's
health and metrics, so that a probe or a scraper holds no secret. They tell
what the server runs and how busy it is, never what a request sent; publish
the port to the clients and monitors alone (DOCKER.md's `-p`).

- `GET /health` answers 200 while a worker can hear a request and 503 when
  none can. A worker can't when no transcriber can be made for it (memory
  or threads ran out, or with `--gpu` its GPU did not open), or when its
  thread has ended. `status` is `ok`, `degraded` when some workers can't,
  or `unavailable` with the 503; `requests` are those in hand; `gpu` is
  whether the server was started with `--gpu`.

  ```json
  {
    "status": "ok",
    "workers": 3,
    "worker_threads": [5, 5, 4],
    "workers_busy": 1,
    "workers_failed": 0,
    "requests": 2,
    "max_requests": 16,
    "fast": false,
    "gpu": false,
    "backend": "neon-sme (...)",
    "compiler": "Apple clang 21.0.0 (clang-2100.4.1.1)"
  }
  ```

- `GET /ping` is `/health`'s status alone, with no body.
- `GET /version` is the server's version and libpiquito's:
  `{"version": "1.0.0-rc.1", "libpiquito": "1.0.0-rc.1"}`.
- `GET /metrics` is Prometheus's text format, named as vLLM's and SGLang's
  are, and as vLLM's own where the measure is the same:

| metric                                                     |                                                                                   |
| ---------------------------------------------------------- | --------------------------------------------------------------------------------- |
| `piquito:audio_seconds_total{model_name}`                  | audio transcribed, in seconds; its rate is the speed                              |
| `piquito:audio_pending_seconds`                            | audio decoded and not yet transcribed; over the speed, how long it will take      |
| `piquito:e2e_request_latency_seconds{model_name}`          | a histogram of the transcriptions' times, from upload in hand to last chunk heard |
| `piquito:num_requests_running`                             | requests begun: decoded, cut into chunks, or their chunks heard                   |
| `piquito:num_requests_waiting`                             | requests holding a slot and not yet begun                                         |
| `piquito:max_requests`                                     | `--max-requests`, the slots                                                       |
| `piquito:http_requests_total{route,code}`                  | the API's answers, by route and status                                            |
| `piquito:workers{state}`                                   | the workers `idle`, `busy` or `failed`                                            |
| `piquito:threads`                                          | `-t`                                                                              |
| `piquito:server_info{version,libpiquito,backend,compiler}` | always 1                                                                          |
| `process_start_time_seconds`                               | when the server started                                                           |

## Benchmarking

`tools/bench.py` times a running server's first model on AliceBench, the
twelve chapters of LibriVox's _Alice's Adventures in Wonderland_ (2:58:51
of 16 kHz FLAC, 170 MB, fetched and checked by SHA-256 the first time),
read through the server's ffmpeg. It sends them 5 times over, 4 at once,
after one untimed pass, and each chapter's answer must be the same bytes
every pass. Give the server at least `--at-once` slots, run it on the
server's own machine with nothing else busy, and give `-t` and `-w` with the
figure. It needs Python 3.8 or later.

```sh
piquito-server -m cohere-transcribe-2.0-nano.pkf --ffmpeg /usr/bin/ffmpeg &
python3 tools/bench.py              # --passes, --at-once, --url, --dir, --save
```

## Checking

`PIQUITO_DIR=../libpiquito cargo test --release` needs the tree's built
`piquito-c` and its models (models/cohere-transcribe-2.0-nano.pkf,
parakeet-tdt-0.6b-v2.pkf and v3); a test whose model is missing returns
without checking. The tests hold:

- **tests/api.rs:** `piquito_json` of test.wav for nano, v2 and v3 (and v2
  and v3 in fast mode) against libpiquito's tests/data documents, less their
  `engine` line, and against piquito-c `--cpu --json`; nano told the
  language against piquito-c `--language`; libpiquito's tiny Cohere model,
  whose words are control characters and pieces of characters, against
  tests/data/test.tiny-cohere.json; a stereo 22.05 kHz WAV; `srt`, `vtt`,
  the VAD, OpenAI's formats and the stream against piquito-c; the errors,
  the key and the models, what a model cannot take, and the formats of
  times on a model without them; the monitoring
  endpoints; and ffmpeg's formats, a damaged M4A and a recording too long
  (with an ffmpeg of 6.0 or later, `PIQUITO_FFMPEG` or on PATH).
- **tests/engine.rs:** requests at once, each against piquito-c; a short
  request done before long ones; a caller that goes; what cannot be heard;
  slots held from before the upload; a job that panics; silence; the
  health; transcribers let go when idle and made again.
- **tests/serve.rs:** the connections' timeouts, a stopped upload's 408,
  and the 503 before an upload.
- **tests/layout.rs:** src/ffi.rs against core/piquito.h and core/wav.h.
- **The unit tests:** the JSON writer's times, strings and token pieces
  against piquito-c's (`sb_time`, `sb_str`, `utf8_whole`).

Beyond the tests, on the M4 Pro with libpktito 1.0.0-rc.1 (2026-12-13), the
release build over HTTP at its default 12 threads gave piquito-c `--cpu
--json`'s bytes for AliceBench chapter 1 (640.5 s) with nano (23 chunks)
and v2 (24), and piquito-c's `--srt` and `--vtt` with nano, v2 and v3.

Before each commit: `scripts/fmt.sh` (cargo fmt, prettier 3.6.2 and ruff
0.14.3 at their defaults; `--check` changes nothing and exits 1 if a file
isn't formatted) and `cargo clippy --all-targets -- -D warnings`.

## License

The code is MIT, as libpiquito's is. Each model file carries its own
licence: Cohere Transcribe 2 is Cohere's, under Apache-2.0; Parakeet Ultra
(Moondream's) and Parakeet v2 and v3 (NVIDIA's) are under CC-BY-4.0; Silero
VAD, inside each file, is MIT. LICENSE has the details.
