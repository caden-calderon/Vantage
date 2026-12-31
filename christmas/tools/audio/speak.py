# /// script
# requires-python = ">=3.11"
# ///
"""Has a stock voice of ElevenLabs say what is written in tools/audio/said.json, once: what is there already is never sent again. What it costs is written down in the log, and past MOST it refuses.

usage: uv run tools/audio/speak.py [--send] [NAME ...]    without --send it only says what it would cost
The key is read from ~/.config/vantage/elevenlabs_api_key at the call and goes nowhere else.
"""
import base64
import json
import ssl
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[2]
TAKES, LOG = ROOT / "out/audio/raw/voice", ROOT / "out/v7/sound/LOG.md"
SPENT = TAKES / "spent.json"
KEPT = ROOT / "out/versions/voices-elevenlabs"
"""Every raw take once more: some of these voices are withdrawn on 2026-12-31 and cannot be asked again."""
KEY = Path.home() / ".config/vantage/elevenlabs_api_key"
MOST = 50000
CERTIFICATES = ("/etc/ssl/certs/ca-certificates.crt", "/etc/ssl/certs/ca-bundle.crt")


def main() -> None:
    said = json.loads(Path(__file__).with_name("said.json").read_text())
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(said["takes"])
    TAKES.mkdir(parents=True, exist_ok=True)
    KEPT.mkdir(parents=True, exist_ok=True)
    spent: dict[str, float] = json.loads(SPENT.read_text()) if SPENT.exists() else {}
    names = [n for n in names if not (TAKES / f"{n}.mp3").exists()]
    more, before = sum(len(said["takes"][n]["text"]) for n in names), sum(spent.values())
    print(f"{', '.join(names) or 'nothing'}: {more} characters; spent so far {before:.0f}")
    if before + more > MOST:
        sys.exit(f"that would go past {MOST} credits")
    if "--send" not in sys.argv:
        return
    # A Python from uv does not know where this machine keeps its certificates.
    trust, one = ssl.create_default_context(cafile=next((f for f in CERTIFICATES if Path(f).exists()), None)), Lock()

    def send(name: str) -> None:
        take = said["takes"][name]
        text = take["text"]
        body = json.dumps({"text": text, "model_id": said["model"], "voice_settings": take["settings"]}).encode()
        ask = urllib.request.Request(f"https://api.elevenlabs.io/v1/text-to-speech/{said['voices'][take['voice']]}/with-timestamps?output_format=mp3_44100_128", body, {"xi-api-key": KEY.read_text().strip(), "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(ask, timeout=100, context=trust) as answer:
                told, cost = json.loads(answer.read()), float(answer.headers.get("character-cost") or len(text))
        except urllib.error.HTTPError as e:
            raise SystemExit(f"{name} was refused: {e.code} {e.read()[:300].decode(errors='replace')}") from None
        sound = base64.b64decode(told["audio_base64"])
        for folder in (TAKES, KEPT):
            # Which character begins when: to cut one line out of several.
            (folder / f"{name}.json").write_text(json.dumps({"text": text, "voice": take["voice"], **(told.get("alignment") or {})}))
            (folder / f"{name}.mp3").write_bytes(sound)
        with one, LOG.open("a") as log:
            spent[name] = max(cost, len(text))
            SPENT.write_text(json.dumps(spent, indent=1))
            log.write(f"- `{name}` ({take['voice']}): {len(text)} characters, {cost:.0f} credits by their count; {sum(spent.values()):.0f} in all\n")

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(send, names))


if __name__ == "__main__":
    main()
