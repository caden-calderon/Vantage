# /// script
# requires-python = ">=3.11"
# ///
"""Asks ElevenLabs for a sound that is described in effects.json, several times over, once each: what is there already is never asked for again. Counts with speak.py, by seconds asked for (40 credits each), or by their own count if that is more.

usage: uv run tools/audio/effects.py [--send] [NAME ...]
"""
import json
import ssl
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import speak

EACH = 40


def main() -> None:
    asked = json.loads(Path(__file__).with_name("effects.json").read_text())
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(asked)
    todo = [(f"fx_{n}_{model[-2:]}_{i}", asked[n], model) for n in names for model in ("eleven_text_to_sound_v2", "eleven_text_to_sound_v3") for i in range(1, asked[n].get("takes", 3) + 1)]
    todo = [t for t in todo if not (speak.TAKES / f"{t[0]}.mp3").exists()]
    spent: dict[str, float] = json.loads(speak.SPENT.read_text())
    more, before = sum(EACH * t[1]["seconds"] for t in todo), sum(spent.values())
    print(f"{len(todo)} sounds, about {more:.0f} credits; spent so far {before:.0f}")
    if before + more > speak.MOST:
        sys.exit(f"that would go past {speak.MOST}")
    if "--send" not in sys.argv:
        return
    trust, one = ssl.create_default_context(cafile=next((f for f in speak.CERTIFICATES if Path(f).exists()), None)), Lock()

    def send(job: tuple[str, dict, str]) -> None:
        name, what, model = job
        body = json.dumps({"text": what["text"], "duration_seconds": what["seconds"], "prompt_influence": what.get("influence", 0.5), "model_id": model}).encode()
        ask = urllib.request.Request("https://api.elevenlabs.io/v1/sound-generation?output_format=mp3_44100_128", body, {"xi-api-key": speak.KEY.read_text().strip(), "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(ask, timeout=100, context=trust) as answer:
                sound, cost = answer.read(), float(answer.headers.get("character-cost") or 0)
        except urllib.error.HTTPError as e:
            raise SystemExit(f"{name} was refused: {e.code} {e.read()[:300].decode(errors='replace')}") from None
        for folder in (speak.TAKES, speak.KEPT):
            (folder / f"{name}.mp3").write_bytes(sound)
        with one, speak.LOG.open("a") as log:
            spent[name] = max(cost, EACH * what["seconds"])
            speak.SPENT.write_text(json.dumps(spent, indent=1))
            log.write(f"- `{name}`: {what['seconds']} s, {cost:.0f} credits by their count; {sum(spent.values()):.0f} in all\n")

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(send, todo))


if __name__ == "__main__":
    main()
