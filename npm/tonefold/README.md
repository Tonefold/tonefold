<div align="center">

<img src="https://cdn.jsdelivr.net/npm/tonefold@0.1.2/assets/logo.png" alt="Tonefold" width="96" height="96">

# tonefold

**The audio context your LLM is missing.**

An LLM reads text. A call or a song reaches it as a transcript, or not at all, and everything the sound carried is gone. Tonefold listens to the recording and writes that part down: a few short, measured lines you hand to your model, in the prompt or through MCP. One native Rust binary. No model to download, no key to set.

[![npm](https://img.shields.io/npm/v/tonefold?color=a61e5d&label=npm)](https://www.npmjs.com/package/tonefold)
[![license](https://img.shields.io/badge/license-Apache--2.0-a61e5d)](https://github.com/Tonefold/tonefold)
![platforms](https://img.shields.io/badge/macOS%20%C2%B7%20Linux%20%C2%B7%20Windows-x64%20%7C%20arm64-555)

</div>

<p align="center"><img src="https://cdn.jsdelivr.net/npm/tonefold@0.1.2/assets/banner.jpg" alt="Every sound has a shape: Tonefold, the open-source listening engine for voice AI agents" width="100%"></p>

## What your LLM gets

Without Tonefold, the model sees a transcript (an illustrative one):

```text
Agent:  Can I confirm the booking for Friday?
Caller: Yes, that works.
```

With Tonefold, it sees the same call plus context it could never get from text:

```text
Agent:  Can I confirm the booking for Friday?
Caller: Yes, that works.

--- audio context (tonefold hear call.wav) ---
call 0:19 | 1 moment to check
0:08  delayed_reply  caller took 4.4s to answer   NOT JUDGED
      check: if they agreed, did the agent confirm before going on?
      confidence: medium | caller's usual gap: not known yet
```

The context block is real output for a real 19-second recording, produced in 74 ms. It is plain text, a few hundred tokens, and **measured, not guessed**: the model reads it like anything else you put in a prompt. The audio itself never enters the model.

Now the model can reason about what the transcript hid: the caller said yes, but only after 4.4 seconds of silence.

## What to check

Four moments are found: `delayed_reply`, `slow_agent_reply`, `dead_air` and `talk_over` (experimental). The last three are judged by numbers in the saved `case.json`. `delayed_reply` needs a phrase in `agent_reply_contains` and a transcript (`--transcript`): see the [quickstart](https://tonefold.dev/docs/quickstart).

## Three ways to give it to your model

### 1. Let your coding agent ask for it (MCP)

Add one line, restart your client, then ask in plain English: *"Analyse every recording in ./calls and tell me which three I should listen to first."* The agent calls Tonefold itself and reads the lines.

```bash
claude mcp add tonefold -- npx -y tonefold      # Claude Code
codex  mcp add tonefold -- npx -y tonefold      # Codex
```

Cursor, Windsurf, Cline and Claude Desktop take the same command in their MCP config:

```json
{ "mcpServers": { "tonefold": { "command": "npx", "args": ["-y", "tonefold"] } } }
```

### 2. Put it in your own prompt

```bash
npx -y tonefold hear call.wav                  # the context for one call, as text
npx -y tonefold hear call.wav json             # the same moments as JSON (`full` for every value)
npx -y tonefold card song.mp3 standard         # the context for a piece of music
```

Run it, paste or pipe the output next to your transcript, send it to any model.

### 3. Call it from your service

```bash
npx -y tonefold http 127.0.0.1:8090
curl -F file=@call.wav "http://127.0.0.1:8090/hear"
curl --data-binary @track.mp3 -H 'x-filename: track.mp3' "http://127.0.0.1:8090/analyze?tier=brief"
```

Local, no keys, binds to your machine. Also for CI: `npx -y tonefold assert call.wav default` exits 1 when a check fails. For Python: `pip install tonefold`.

## What goes into the context

**For a call** (caller on the left channel, agent on the right): one summary line, then the moments worth checking, worst first. `--verbose` adds pitch, pace and line quality.

- **Timing:** pauses at 10 ms resolution, judged against *that caller's own usual*; agent latency; dead air
- **Overlap:** an interruption told apart from a friendly "uh-huh"
- **Delivery:** pace and pitch range, labelled as estimates
- **The line itself:** bandwidth, noise, clipping, dropouts, so the model knows when to distrust the transcript
- **The call as a whole:** reachability (human, voicemail, IVR, hold music), transcript trust per turn, and agent-voice drift since your last release
- **Left out on purpose:** emotions. It reports pauses, overlaps and levels, never "the caller was angry", and `tonefold_check` flags agent text that claims otherwise.

**For music**, a card in three sizes, so you choose how much context to spend (measured on a 150 s song):

| Size | About | Contains |
|---|---|---|
| `brief` | 450 tokens | tempo and meter, key, loudness against streaming norms, form, the strongest events |
| `standard` | 1,200 tokens | plus mix balance, groove, chords, vocals, melody, every event |
| `full` | 2,700 tokens | plus energy curves for every bar |

Every loudness and tone value carries a **percentile against a 5,000-track reference set** ("loud, p72"), so the model gets meaning, not just a number. Ask follow-up questions about a track (`query`), diff two takes (`compare`), or order many against a reference (`rank`).

## The tools your agent gets

| Tool | Gives the model |
|---|---|
| `tonefold_hear` | The turn-by-turn context for a two-channel call |
| `tonefold_turn` | One turn as JSON, with evidence and the reason when a value is n/a |
| `tonefold_assert` | Pass or fail on latency, dead air, interruptions, line quality, voice drift |
| `tonefold_check` | A flag for emotion words said of the caller in text an agent produced |
| `tonefold_replay` | One recording under several sets of host signals, compared |
| `tonefold_analyze` | The context card for a track, at the size you pick |
| `tonefold_query` / `tonefold_compare` / `tonefold_rank` | Bar-level answers, a diff of two takes, an ordering of many |
| `tonefold_speech_glossary` / `tonefold_glossary` | What every field and unit means, so the model reads it correctly |
| `tonefold_forget_baseline` | Erase a caller's stored baseline |

## Built so the context can be trusted

- **Deterministic.** The same file gives the same lines on every machine. If a number changed, the audio changed.
- **Every reading shows its work:** a value, a confidence, the evidence, or the plain reason it is `n/a`.
- **Private by default.** Audio never leaves the process. DTMF digits are counted, not reported (they can be PINs). A human agent's voice gets timing only unless you opt in. Outbound pushes go only to URLs you allow-list.
- **Fast.** About 74 ms for a short call, about 230 ms for a 32 s music file on this build. The three small trained models (about 3 MB) are built into the binary. Quality is never traded for speed.

## How far to trust it

Honest numbers beat impressive ones.

- **Exact** (arithmetic on samples and timestamps): pause and latency, dead air, level, loudness, true peak.
- **Estimates**: pace, pitch range, voice quality, and backchannel versus interruption (hand-set rules, not a trained model).
- **Real phone calls with human labels** (CallHome, 8 kHz, about 17 hours): speech activity F1 0.92, median onset error 30 ms.
- **Clean separated channels** are its best case. On messy, crosstalk-heavy meeting audio it is much weaker, and the docs say so.
- **Music**: tempo exact-level 62.9% (89.3% within x2/x3) on 698 labelled clips; vocal presence 74.0% on held-out songs. Key, chords and sections are heuristic, and the cards say so.

It reads recordings. It does not sit in a live call, and it never identifies a person from their voice.

## Platforms

One install line everywhere. npm fetches only the binary for your machine.

| macOS | Linux (static, any distro) | Windows |
|---|---|---|
| Apple silicon, Intel | x64, arm64 | x64 |

Node 16 or newer for the launcher. The engine is a self-contained native binary with no runtime dependencies.

## Also available

- `pip install tonefold`: the same engine as a Python library, command included
- A playground that runs entirely in your browser (drop a file, nothing is uploaded), docs and use cases: **https://tonefold.dev**
- Give your agent the manual: `https://tonefold.dev/SKILL.md`

## Contributing and licence

Issues, ideas and recordings that break it are welcome: [github.com/Tonefold/tonefold](https://github.com/Tonefold/tonefold). Apache-2.0.
