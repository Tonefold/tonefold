<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img src="docs/logo-light.svg" alt="Tonefold logo" width="110">
  </picture>
</p>

<h1 align="center">Hear what your voice agent's<br>transcripts miss</h1>

<p align="center">Tonefold is an open-source listening engine, written in Rust.<br>It reads a call recording and tells your LLM what the words left out.</p>

<p align="center">
  <a href="https://www.npmjs.com/package/tonefold"><img src="https://img.shields.io/npm/v/tonefold?color=a61e5d&label=npm" alt="npm"></a>
  <a href="https://pypi.org/project/tonefold/"><img src="https://img.shields.io/pypi/v/tonefold?color=a61e5d&label=pypi" alt="PyPI"></a>
  <a href="https://github.com/Tonefold/tonefold/actions/workflows/build.yml"><img src="https://github.com/Tonefold/tonefold/actions/workflows/build.yml/badge.svg" alt="build"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-8fb0c4" alt="Apache 2.0"></a>
  <img src="https://img.shields.io/badge/built%20with-Rust-e8a24a" alt="Built with Rust">
</p>

<p align="center">
  <b><a href="#try-it-in-ten-seconds">Try it</a></b> ·
  <b><a href="#what-it-finds">What it finds</a></b> ·
  <b><a href="#connect-your-coding-tool">Connect</a></b> ·
  <b><a href="#how-it-works">How it works</a></b> ·
  <b><a href="#how-far-to-trust-it">Accuracy</a></b>
</p>

<p align="center"><img src="docs/banner.jpg" alt="Tonefold: every sound has a shape" width="100%"></p>

---

## Try it in ten seconds

```bash
npx -y tonefold hear call.wav
```

```bash
pip install tonefold && tonefold hear call.wav
```

A two-channel recording works best (caller on one side, agent on the other). WAV, MP3, FLAC, AAC and OGG are read. **Your audio never leaves your machine.**

## What it finds

| | Finding | The question it answers |
|---|---|---|
| ⏳ | **Delayed reply** | Did the caller hesitate before answering? |
| 🔇 | **Dead air** | Did the line go quiet with nobody taking the turn? |
| 🗣️ | **Talk over** | Who cut whom off? (experimental) |
| ⏱️ | **Reply time** | How long did your agent keep them waiting? |
| 📶 | **Line quality** | Is the audio too damaged to trust the transcript? |
| ☎️ | **Who picked up** | A person, a voicemail, a phone menu, hold music? |
| 📴 | **Hang-ups** | What was happening when they left? |
| 🔁 | **Repeats** | Did the caller have to say it again? |

Who picked up, hang-ups and repeats come with the `full` output; hang-ups need who ended the call, and repeats need your transcript.

**It also reads music:** `tonefold card song.mp3` gives tempo, key, loudness against streaming platforms, tonal balance, groove, chords and form.

## Turn a bad call into a test

The part that pays for itself. Keep the moment that went wrong, then run every new build against it.

```bash
tonefold save call.mp3                               # keeps the clip and what should have happened
tonefold test tonefold-cases/<id> --against new.mp3  # exit 0 pass, 1 fail, 2 not judged
tonefold assert call.wav default                     # latency, dead air, interruptions, line quality
tonefold batch ./calls                               # worst calls first
```

Four moments are found: `delayed_reply`, `slow_agent_reply`, `dead_air` and `talk_over` (experimental). The last three are judged by numbers in the saved `case.json`. `delayed_reply` needs a phrase in `agent_reply_contains` and a transcript (`--transcript`): see the [quickstart](https://tonefold.dev/docs/quickstart).


## Connect your coding tool

Add Tonefold once, then ask in plain English: *"Listen to every recording in ./calls and tell me which three to open first."*

<table>
  <tr>
    <td align="center"><img src="docs/claudecode.svg" alt="Claude Code" width="260"></td>
    <td align="center"><img src="docs/codex.svg" alt="Codex" width="260"></td>
    <td align="center"><img src="docs/antigravity.svg" alt="Antigravity" width="260"></td>
  </tr>
</table>

**Claude Code**

```bash
claude mcp add tonefold -- npx -y tonefold
```

**Codex**

```bash
codex mcp add tonefold -- npx -y tonefold
```

**Antigravity**

```bash
agy mcp add tonefold npx -y tonefold
```

<details>
<summary><b>Cursor, Windsurf, Cline, Claude Desktop, or your own service</b></summary>

Any MCP client takes this:

```json
{ "mcpServers": { "tonefold": { "command": "npx", "args": ["-y", "tonefold"] } } }
```

Over HTTP:

```bash
tonefold http 127.0.0.1:8090
curl -F file=@call.wav http://127.0.0.1:8090/hear
```

Or paste the output of `tonefold hear call.wav` next to your transcript. It is plain text, a few hundred tokens.

</details>

## How it works

```mermaid
flowchart LR
    A[📞 Recording] --> B[Decode]
    B --> C[Who spoke when]
    C --> D[Measure<br/>pauses · pace · pitch · line]
    D --> E[Facts<br/>value + confidence]
    P[(Pack<br/>your thresholds)] --> F
    E --> F[Moments<br/>pass · fail · not judged]
    F --> G[🤖 Your LLM]
    F --> H[✅ Your CI]
```

- **Same audio, same answer.** Deterministic on every machine, so you can diff it and test it.
- **Fast.** The 19 to 27 second demo calls take 0.12 to 0.21 s on an Apple M4. A five minute call takes about 2 s.
- **Honest.** Below its confidence threshold a value reads `n/a`, with the reason.
- **Yours to tune.** Thresholds live in [`packs/default`](packs/default), not in the code.

**Gate your CI** with one step:

```yaml
- uses: Tonefold/tonefold/.github/actions/tonefold-assert@main
  with:
    call: test-calls/booking.wav
```

## Privacy

Audio stays in the process. Keypad digits are counted, never reported. A person is never identified by their voice: no speaker embeddings, no biometrics. Sending results anywhere is off unless you list the address in `TONEFOLD_PUSH_ALLOW`.

## How far to trust it

Exact arithmetic on samples: pause, reply time, dead air, level. Everything else is an estimate, and these are the numbers to believe:

| Tested on | What it measured | Result |
|---|---|---|
| 128 real phone call excerpts (CallHome) | speech detection F1 | 0.92 |
| Same calls | overlaps found within 0.5 s | 68% |
| Held-out multi-person meetings (AMI) | speech detection F1 | 0.52 |
| Same meetings | interruption F1 | 0.52 |

Clean two-channel calls are where it is strong. Messy overlapping audio is where it is weak. Those phone calls were friends and family, not call centres.

## Repository map

| Path | What lives there |
|---|---|
| `crates/tonefold-speech` | turns, pauses, overlaps, moments |
| `crates/tonefold-music`, `-harmony`, `-groove`, `-structure` | the music side |
| `crates/tonefold-dsp`, `-fft`, `-decode` | loudness, spectra, decoding |
| `crates/tonefold-server` | the CLI, MCP server and HTTP API |
| `crates/tonefold-py`, `-node`, `-wasm` | Python, Node and browser bindings |
| `crates/tonefold-eval` | accuracy gates and speed checks |
| `packs`, `specs` | thresholds and ready-made checks |

```bash
git clone https://github.com/Tonefold/tonefold && cd tonefold
cargo build --release
./target/release/tonefold hear call.wav
```

## Credits

The small music models were trained with the help of public research data: [Beat This!](https://github.com/CPJKU/beat_this) (teacher for beats), FMA, MTG-Jamendo, Ballroom, GiantSteps and SALAMI. No training audio is shipped here. Call analysis needs no neural model.

<sub>Tool names and marks belong to their owners and are shown only to name what Tonefold connects to.</sub>

## Contributing

Found a call it reads wrong? That is the most useful thing you can send. See [CONTRIBUTING.md](CONTRIBUTING.md).

<p align="center"><b>If Tonefold caught something your transcript missed, a ⭐ helps others find it.</b></p>
