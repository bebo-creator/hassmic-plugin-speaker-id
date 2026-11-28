# Changelog

Versions as the Echo shows them (the manifest's `version_name`); the number in brackets is the manifest's `version`,
which every update raises. Each version keeps the voices the one before learned.

## 0.4.0 (5) — 28 November 2026

- **Up to 8 samples per voice** instead of one average: the likeness with a voice is the mean of its two nearest
  samples. A voice keeps its different sides (close, from afar, tired, a cold), and one wrong sample never moves the
  others: a new one takes the place of the oldest, a near copy of a sample only refreshes it.
- **Named only when clear**: the best voice has to be 10 points ahead of the next one, or the request is unknown and
  nothing is learned from it.
- **A new voice only from a new person**: three alike unknown requests that also resemble a known voice above the
  Threshold are that person said differently, and are dropped instead of becoming a second voice of them.
- A request whose audio arrived incomplete is not judged.
- Storage: the voice prints as int8 (at most 6.4 kB), written at most once a minute, at once on Forget and on stop.
  The voices of 0.2 and 0.3 are kept: each one's average becomes its first sample.
- Forget also clears the unknown requests kept, so they do not become a voice in the place just freed.
- The log has one line per request, numbers only: the seconds of speech and the likeness with each voice.

## 0.3.0 (4) — 27 November 2026

- Changes while tried on the Echo; the voices, the entities and the settings stay those of 0.2.

## 0.2.1 (3) — 27 November 2026

- Fixes while tried on the Echo; nothing changes for Home Assistant.

## 0.2.0 (2) — 27 November 2026

- **No enrolment**: up to three voices, learned by themselves from the requests. Three alike unknown requests become
  the next free voice; every clear request of a voice refreshes it.
- Home Assistant gets `Voice 1`, `Voice 2` and `Voice 3` (on for the last speaker) and the card's statistics row.
- Settings: a name per voice, **Threshold** (50), **Learns above** (60), **Longest speech used** (4 s).
- **Forget voice 1/2/3** and **Forget all voices**, each with a second press within 10 s.
- The voices learned by 0.1 are kept: the first three become Voice 1 to 3.

## 0.1.0 (1) — 27 November 2026

- The first version: voices learned by name from a few requests each, sent to Home Assistant as the name, a
  confidence and an event.