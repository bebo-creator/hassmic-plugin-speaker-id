# Speaker ID

**Tells Home Assistant who just spoke to your Echo, and learns the voices by itself.**

A plugin for [echo-dot-assist](https://github.com/Gamer92000/echo-dot-assist) (hassmic). After every request
("Alexa, turn on the light") it compares the voice with the voices it has heard before and turns on
`Voice 1`, `Voice 2` or `Voice 3` in Home Assistant. There is no enrolment and nothing to train: the household
talks to the Echo as always, and the voices sort themselves out. It runs on the Echo; the audio never leaves it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/overview-dark.svg">
  <img alt="A request goes from the Echo to Home Assistant as always. hassmic hands Speaker ID a one-way copy of its audio. On the Echo, Speaker ID cuts the silence, makes a voice print with ECAPA-TDNN and compares it with up to 8 samples of each of three voices. Home Assistant gets Voice 1, 2 or 3 turned on, and the plugin's card shows the statistics." src="docs/img/overview-light.svg">
</picture>

> [!CAUTION]
> **Vibecoded, unaudited, your risk.** Code and docs were written by an AI (Claude) in conversation with the author,
> and tried on one Echo Dot 5. Telling voices apart is a guess, not a proof: a recording or a similar voice fools it.
> **Never use it to unlock a door, disarm an alarm or anything else that needs to know who it really is.**

## What you get

|                                              |                                                                        |
|----------------------------------------------|------------------------------------------------------------------------|
| Who spoke the last request                   | ✅ `Voice 1`, `Voice 2`, `Voice 3` in Home Assistant (on/off)           |
| Enrolment, training, recordings              | – none: it learns from the requests themselves                         |
| New person in the house                      | ✅ becomes the next free voice after three requests that sound alike    |
| A voice that changes (a cold, a child growing up) | ✅ every clear request refreshes that voice's samples             |
| Names                                        | ✅ "Voice 1 name" … on the plugin's card                               |
| Statistics                                   | ✅ on the plugin's card: requests, known, unknown, per voice, the last  |
| Runs on                                      | the Echo itself; no network, no cloud, no Home Assistant add-on        |
| Time per request (Echo Dot 5)                | about 0.7 s for each second of speech: 1–3 s after the request ends    |

|    | Tried on                          |                                                          |
|----|-----------------------------------|----------------------------------------------------------|
| ✅ | Echo Dot 5th gen (`cannoli`)      | since 27 November 2026, an adult and a child             |
| 🧪 | every other model hassmic runs on | builds for all of them (ARMv7); slower CPUs answer later |

## How it works

1. hassmic gives the plugin a one-way copy of each request's audio (`request.audio`): from the wake word to the end
   of the request, exactly what Home Assistant gets. The plugin cannot change, delay or answer a request.
2. The silence before and after the speech is cut off; at most 4 s of speech are used ("Longest speech used").
   Under 1 s of speech the request is "too short" and not judged. A request whose audio arrived incomplete is not
   judged either.
3. [ECAPA-TDNN](https://huggingface.co/Wespeaker/wespeaker-voxceleb-ecapa-tdnn512) (WeSpeaker, trained on VoxCeleb)
   turns the speech into a voice print: 192 numbers that are close for the same voice and far apart for different
   ones, whatever the words. The model runs in plain C inside the plugin.
4. The voice print is compared with up to 8 samples of each voice. The **likeness** with a voice is the mean of its
   two nearest samples, as a number from 0 to 100. It is not a probability: two takes of the same person usually
   score 55–85, two different people usually under 30.
5. The best voice wins if its likeness reaches the **Threshold** and it is at least 10 points ahead of the next
   voice. If it also reaches **Learns above**, the request becomes one of that voice's samples (in place of the
   oldest when there are 8; a near copy of a sample only refreshes it).
6. Anything else is **unknown**. Unknown requests are kept (8 at most). When three of them sound alike, they become a
   new voice in the next free place, unless they also resemble a voice it knows (then they are the same person,
   said differently, and are dropped).

## Install

1. On the Echo's settings page, **Plugins**: switch on **Plugins** and **Community plugins**.
2. Install **Speaker ID**: from **Browse plugins** once the plugin index lists it, or from a file now: download
   `speaker-id-<version>.hmp` from [Releases](../../releases) and pick it with **Install from file**. The Echo shows
   what it may do ("Hears everything said to this Echo after the wake word or the button") and waits for its action
   button: press it once.
3. On the plugin's card, **Voice model**: click **ECAPA-TDNN 512 (fp16, 12.5 MB)** to fetch it, or upload
   [`models/ecapa512_fp16.spk`](models/ecapa512_fp16.spk). The card's row turns to "0 requests · …".
4. Talk to the Echo as always. The first person becomes `Voice 1` after three requests; the next one `Voice 2`.
   See which one lights up and write the names on the card.

The author's key, as the Echo shows it for this plugin: **`a71d 3d59 230a 6670`**. An Echo pins it at the first
install and takes updates only with it.

## In Home Assistant

| Entity | What it says |
|---|---|
| `binary_sensor.<echo>_plugin_<n>_speaker_id_voice_1` | **on**: the last judged request was Voice 1. It stays on until another voice, an unknown or a too short request comes |
| `binary_sensor.<echo>_plugin_<n>_speaker_id_voice_2` | the same for Voice 2 |
| `binary_sensor.<echo>_plugin_<n>_speaker_id_voice_3` | the same for Voice 3 |
| `sensor.<echo>_plugin_<n>_speaker_id_statistics` | the card's statistics row. It changes after **every** judged request, so it is also the trigger for "each time someone speaks" |

| Action | |
|---|---|
| `esphome.<echo>_p<n>_speaker_id_forget_1` (`_2`, `_3`) | **Forget voice 1** (2, 3): frees that place |
| `esphome.<echo>_p<n>_speaker_id_reset` | **Forget all voices**: all voices, the unknown ones and the counters |

`<echo>` is your Echo's name in Home Assistant (as in `media_player.<echo>`), `<n>` the number hassmic gave the plugin
on that Echo. The easiest way to the real ids: **Settings → Devices & services → Entities**, search `speaker_id`.
The same actions are the **Run** buttons on the card; each wants a second press within 10 s.

## The plugin's card

```
Voice 1          On
Voice 2          Off
Voice 3          Off
Statistics       148 requests · 137 known · 10 unknown · 1 too short | Anna 95 · Max 41 · Voice 3 free
                 | 2 unknown kept | last: Max, likeness 59, 2.6 s
Forget voice 1   [Run]
Forget voice 2   [Run]
Forget voice 3   [Run]
Forget all voices [Run]
```

- **known / unknown / too short**: how every request since the start (or the last "Forget all") was judged.
- **Anna 95**: the voice's name and how often it was heard; **free**: a place nobody holds.
- **unknown kept**: unknown requests waiting to become a new voice.
- **last**: the last request, its likeness with the voice it was given (or the nearest one), and how long the Echo
  worked on it.

## Thresholds

The **likeness** is the number the plugin works with: 0 to 100, how close a request's voice print is to a voice's
samples. The two numbers you can set decide what it does with it.

| Setting | Default | What it decides | Higher | Lower |
|---|---|---|---|---|
| **Threshold** | 50 | The least likeness for a request to be given a voice. Below it the request is unknown. It is also the line for new voices: three alike unknown requests become a new voice only if none of them reaches it with a known voice | fewer wrong names, more unknown; a guest more easily gets a voice of their own | fewer unknown; a guest is more easily taken for someone you know |
| **Learns above** | 60 | The least likeness for a named request to become one of its voice's samples | learns more slowly, only from clear requests | learns faster, and a doubtful request may slip in |
| **Longest speech used** | 4 s | Speech beyond it is not used | a little surer, slower (about 0.7 s per s on an Echo Dot 5) | faster, a little less sure |
| Lead | 10, fixed | The best voice must be at least this far ahead of the next, or the request is unknown | | |

Keep **Learns above** at or over **Threshold**: a voice should learn only from requests it is sure of.

```
likeness  0 ─────────────── 30 ──────────── 50 ───────── 60 ─────────────── 100
          different people       unsure        named      named and learned
                                  │             │          │
                                  │         Threshold   Learns above
                                  └─ small households may move Threshold down here
```

Which values suit your home:

| Household | Threshold | Learns above | Why |
|---|---|---|---|
| Two or more adults, guests now and then | **50** (default) | **60** (default) | a balance between wrong names and unknown |
| An adult and a child, nobody else | 30–40 | 55–60 | their voices are far apart, while a child's short commands score low (35–55): a lower Threshold names nearly all of them and still keeps the two apart |
| Two alike voices (siblings, a parent and a grown-up child) | 55–60 | 65–70 | the voices are close: ask for more likeness; expect more unknown |

Change one number at a time and watch **last: …, likeness** on the card for a day before the next.
If a voice keeps getting wrong names, **Forget voice N** and let it learn again with a higher Threshold.

## Automations

The idea in one line: **a voice sensor turns on when that person speaks**, and stays on until someone else does.
Home Assistant does the rest. Three small examples, written for an Echo called `my_echo` with the plugin as number
`1`: put in your own ids from the table above.

### Greet a person when it is their turn

Fires when the speaker **changes** to Voice 1: two requests of Voice 1 in a row turn it on once.

```yaml
alias: "Speaker ID: greet Voice 1"
triggers:
  - trigger: state
    entity_id: binary_sensor.my_echo_plugin_1_speaker_id_voice_1
    from: "off"
    to: "on"
actions:
  - action: assist_satellite.announce
    target:
      entity_id: assist_satellite.my_echo_assist_satellite
    data:
      message: "Hello, Anna"
mode: single
```

### Count every request of each person

The statistics row changes after **every** judged request, so it fires each time, even when the same person speaks
twice. One `counter` helper per voice.

```yaml
alias: "Speaker ID: count requests"
triggers:
  - trigger: state
    entity_id: sensor.my_echo_plugin_1_speaker_id_statistics
actions:
  - choose:
      - conditions:
          - condition: state
            entity_id: binary_sensor.my_echo_plugin_1_speaker_id_voice_1
            state: "on"
        sequence:
          - action: counter.increment
            target:
              entity_id: counter.requests_voice_1
      - conditions:
          - condition: state
            entity_id: binary_sensor.my_echo_plugin_1_speaker_id_voice_2
            state: "on"
        sequence:
          - action: counter.increment
            target:
              entity_id: counter.requests_voice_2
mode: queued
```

### Quieter for the child

Voice 2 is the child: the Echo turns down when they speak, and back up when anyone else does.

```yaml
alias: "Speaker ID: child's volume"
triggers:
  - trigger: state
    entity_id: binary_sensor.my_echo_plugin_1_speaker_id_voice_2
    to:
      - "on"
      - "off"
actions:
  - action: media_player.volume_set
    target:
      entity_id: media_player.my_echo
    data:
      volume_level: "{{ 0.4 if trigger.to_state.state == 'on' else 0.7 }}"
mode: restart
```

> [!NOTE]
> The answer comes 1–3 s after the request ends, often while the reply already plays. Use it for what comes next,
> not to change the reply to that very request.

## Limits

- Voices are numbered in the order they are first heard; which one is whom you see when they light up.
- Three places. A guest who talks three times takes a free one: **Forget voice N** frees it again.
- Short commands under about 1.5 s of speech are less sure; under 1 s they are not judged.
- Each Echo learns its own voices: another Echo starts from nothing.
- Not a lock, not a proof (see the caution at the top).

## Privacy

- **What it hears**: each request said to this Echo after the wake word or the button, as a copy. Nothing between
  requests, nothing while the microphones are off.
- **What it keeps**: up to 8 voice prints per voice and 8 unknown ones (192 numbers each, int8) and the counters:
  at most 6.4 kB on the Echo, written at most once a minute. No audio, no words.
- **What it sends**: the three sensors and the statistics row to Home Assistant, through hassmic. It has no network
  of its own (no `net.*` capability).
- **Its log**: one line per request with the seconds of speech and the likeness with each voice, numbers only.

## Building

```sh
make            # build/speaker-id-<version>.hmp, signed with secrets/author.key
make host       # build/speaker-id-host: the same plugin for the PC
make test       # against a stand-in hassmic (tools/broker_test.py), with LibriSpeech voices
make model      # models/ecapa512_fp16.spk from WeSpeaker's ONNX (tools/onnx2spk.py)
```

| File | |
|---|---|
| `src/fbank.c` | Kaldi filter banks as WeSpeaker computes them |
| `src/ecapa.c` | ECAPA-TDNN 512 in plain C (cosine ≥ 0.999999 against onnxruntime) |
| `src/spkmodel.c` | the `.spk` format: named tensors (f32, f16, int8) with a CRC-32 |
| `src/main.c` | the plugin: the request's audio, the voices, the card, storage |
| `sdk/` | hassmic's plugin SDK, from [hassmic-plugin-template](https://github.com/Gamer92000/hassmic-plugin-template) |

## Licence

Apache License 2.0 ([`LICENSE`](LICENSE)). The voice model is converted from
[WeSpeaker's ECAPA-TDNN 512](https://huggingface.co/Wespeaker/wespeaker-voxceleb-ecapa-tdnn512), trained on
[VoxCeleb](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/), Apache License 2.0. `sdk/hmplugin.c` is hassmic's (MIT).
The tests use [LibriSpeech](https://www.openslr.org/12) (CC BY 4.0).