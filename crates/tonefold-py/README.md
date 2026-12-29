<div align="center">

# tonefold

**The audio context your LLM is missing.**

An LLM reads text. A call or a song reaches it as a transcript, or not at all, and everything the sound carried is gone. Tonefold listens to the recording and writes that part down: a few short, measured lines you hand to your model. One native Rust engine, as a **Python library** and as the **`tonefold` command** (CLI, MCP server, local HTTP API). No model to download, no key to set.

</div>

```bash
pip install tonefold
```

## What your LLM gets

```python
import tonefold

context = tonefold.hear("call.wav")      # a few lines of plain text

prompt = f"""Transcript:
Agent:  Can I confirm the booking for Friday?
Caller: Yes, that works.

Audio context:
{context}

Did the caller really agree?"""
```

`context` is real output for a real 19-second recording, produced in 74 ms:

```text
call 0:19 | 1 moment to check
0:08  delayed_reply  caller took 4.4s to answer   NOT JUDGED
      check: if they agreed, did the agent confirm before going on?
      confidence: medium | caller's usual gap: not known yet
```

The transcript says the caller agreed. The context says they waited 4.4 seconds first. It is measured, not guessed, and it is a few hundred tokens: the model reads it like anything else in a prompt, and the audio itself never enters the model.

## Calls

Two channels: the caller on the left, the agent on the right.

```python
import json, tonefold

tonefold.hear("call.wav")                          # the lines: what an LLM or a person reads
data = json.loads(tonefold.hear("call.wav", format="json"))   # every value, with evidence
tonefold.hear("call.wav", format="otel")           # OpenTelemetry log records
tonefold.turn("call.wav", 2)                       # one turn (t2) with every reading and its evidence

report, passed = tonefold.assert_call("call.wav")  # CI gate: built-in limits (or pass your own spec)
assert passed, report

tonefold.batch("./calls")                          # a folder, worst call first (JSON)
tonefold.conform("script.txt", "render.wav", "reference.wav")   # did a TTS render do what its tags asked?
tonefold.check_text(agent_reply)                   # emotion words said of the caller (Tonefold never produces them)
tonefold.speech_glossary()                         # what every field means
```

What goes into the context: pauses at 10 ms resolution judged against *that caller's own usual*, interruptions told apart from backchannels, agent latency, dead air, pace, pitch range, line quality (bandwidth, noise, clipping, dropouts), transcript trust per turn, reachability (human, voicemail, IVR, hold music), agent voice drift, and one summary line per call.

## What to check

Four moments are found: `delayed_reply`, `slow_agent_reply`, `dead_air` and `talk_over` (experimental). The last three are judged by numbers in the saved `case.json`. `delayed_reply` needs a phrase in `agent_reply_contains` and a transcript (`--transcript`): see the [quickstart](https://tonefold.dev/docs/quickstart).

## Music

The context for a track comes in three sizes, so you choose how much to spend (measured on a 150 s song): `brief` about 450 tokens, `standard` about 1,200, `full` about 2,700.

```python
print(tonefold.analyze("song.mp3", tier="brief"))        # brief | standard | full: the card an LLM reads
print(tonefold.query_track("song.mp3", "events"))        # a bar-level question
print(tonefold.compare("take1.mp3", "take2.mp3"))        # largest difference first
print(tonefold.rank(["a.mp3", "b.mp3", "c.mp3"], "reference.mp3"))
```

Tempo, meter and bars, key and chords, sections, vocals, and loudness to the broadcast standard (LUFS, true peak, loudness range), each with a percentile against a 5,000-track reference set. Three small trained models ship inside the package (about 3 MB). Nothing is downloaded at run time.

## The command line, MCP server and HTTP API come with it

`pip install tonefold` also puts the `tonefold` command on your PATH:

```bash
tonefold hear call.wav                 # one call
tonefold batch ./calls                 # a folder, worst first
tonefold assert call.wav default       # exits 1 when a check fails
tonefold card song.mp3 brief           # music
tonefold http 127.0.0.1:8090           # local HTTP API
```

Give your coding agent (Claude Code, Codex, Cursor, Windsurf, Cline, Claude Desktop) the tools:

```bash
claude mcp add tonefold -- uvx tonefold        # or: pipx run tonefold
```

```json
{ "mcpServers": { "tonefold": { "command": "uvx", "args": ["tonefold"] } } }
```

The audio never enters the model's context; only a few short measured lines do.

## Built to be believed

- **Deterministic.** The same file gives the same numbers on every machine.
- **Never emotions.** Pauses, overlaps and levels, not "angry". `check_text` flags agents that claim otherwise.
- **Every reading shows its work**: a value, a confidence, the evidence, or the plain reason it is `n/a`.
- **Private.** Audio never leaves the process. DTMF digits are counted, not reported. A human agent's voice gets timing only unless you opt in.
- **The GIL is released** during analysis, so threads and async workers analyse in parallel.

## How far to trust it

- **Exact** (arithmetic on samples and timestamps): pause and latency, dead air, level, loudness, true peak.
- **Estimates**: pace, pitch range, voice quality, backchannel versus interruption (hand-set rules, not a trained model).
- **Real phone calls with human labels** (CallHome, 8 kHz, about 17 hours): speech activity F1 0.92, median onset error 30 ms.
- Clean separated channels are the best case. On messy, crosstalk-heavy meeting audio it is much weaker.
- **Music**: tempo exact-level 62.9% (89.3% within x2/x3) on 698 labelled clips; vocal presence 74.0% on held-out songs. Key, chords and sections are heuristic, and the cards say so.

It reads recordings. It does not sit in a live call, and it never identifies a person from their voice.

## Platforms

Python 3.9 or newer, one wheel per platform: macOS (Apple silicon, Intel), Linux (x64, arm64), Windows (x64).

Also on npm: `npx -y tonefold`. Source and issues: https://github.com/Tonefold/tonefold. Licence: Apache-2.0.
