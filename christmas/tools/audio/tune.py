"""The tune at the party, as it is written: ours, a jive of 32 bars in C, three times round. Its hook is a peal of bells falling, first from C, then from D, then from E; in the middle of the second time round
the guitar cannot help itself and plays Deck the Halls (a Welsh tune, in print by 1794). Who plays it, and how, is in band.py.

A line is written as NOTE:BEATS, one after the other; r is a rest; what is longer than the bar goes on into the next. Behind a length: ^ louder, . short, ~ bent up into, / scooped, v falls off at the end, t the note is one of three in a beat.
Eighths are written even and swung by whoever plays.
"""
from fractions import Fraction

BPM = 138
BARS = 96
BEATS = BARS * 4

# --- The tune
HEAD = "C5:1^ B4:.5 G4:1^ E4:.5 G4:.5 A4:1.5/  r:.5 E4:.5 G4:.5 E4:1.5  D5:1^ C5:.5 A4:1^ F4:.5 A4:.5 B4:1.5/  r:.5 F4:.5 A4:.5 G4:1.5  E5:1^ D5:.5 C5:1^ Bb4:.5 C5:.5 A4:1.5/  C5:.5 A4:.5 Ab4:1^ C5:.5 G4:1.5"
AGAIN = "C5:.5.^ C5:.5 B4:.5 G4:1^ E4:.5 G4:.5 A4:1.5/  r:.5 E4:.5 G4:.5 A4:.5 G4:.5 E4:.5.  D5:.5.^ D5:.5 C5:.5 A4:1^ F4:.5 A4:.5 B4:1.5/  r:.5 D5:.5 B4:.5 A4:.5 G4:1  E5:.5.^ E5:.5 D5:.5 C5:1^ Bb4:.5 C5:.5 A4:1.5/  C5:.5 A4:.5 Ab4:.5^ C5:.5 Ab4:.5 G4:1.5"
"""The same, as somebody plays it who has just played it."""
TWICE = "C4+C5:1^ B4:.5 G4+E4:1^ E4:.5 G4:.5 A4:1/ C5:.5^  r:.5 A4:.5 G4:.5 E4:1.5  D4+D5:1^ C5:.5 A4+F4:1^ F4:.5 A4:.5 B4:1/ D5:.5^  r:.5 B4:.5 A4:.5 G4:1.5  E4+E5:1^ D5:.5 C5+E4:1^ Bb4:.5 C5:.5 A4:1.5/  C5:.5 A4:.5 Ab4+C5:1^ C5:.5 G4:1.5"
"""And as he plays it when everybody is on the floor."""
A1 = HEAD + "  E4:.5 G4:.5 A4:.5 C#5:.5 E5:.5 D5:1.5^/  C5:.5 A4:.5 B4:.5 G4:.5. r:1"
"""Asks."""
A2 = HEAD + "  F4:.5 A4:.5 B4:.5 D5:.5 B4:.5 C5:1.5^/  r:.5 G4:.5 E4:.5 C4:1v r:.5"
"""And answers, with the same peal."""
END = A2[len(HEAD) :]
A2B, A1C, A2C = AGAIN + END, TWICE + A1[len(HEAD) :], TWICE + END
B = ("F4:.5 A4:.5 C5:.5 E5:2.5^/  F#4:.5 A4:.5 C5:.5 Eb5:2.5^/  G4:.5 C5:.5 E5:.5 G5:1.5^/ E5:1  r:4  F4:.5 A4:.5 C5:.5 F5:2.5^/  F4:.5 Ab4:.5 C5:.5 F5:1^/ D5:1.5  E5:1.5^ C5:.5 A4:1 F#4:.5 A4:.5  G4:.5.^ r:1 G4:.5 A4:.5 Bb4:.5 B4:1v")
"""The middle climbs where the rest falls: the same peal upside down, over a bass that goes up by half tones."""

# --- What it stands on, by half bars
CHORDS_A = "C C Am Am Dm7 Dm7 G7 G7 C C7 F Fm6 C A7 Dm7 G7"
CHORDS_A2 = "C C Am Am Dm7 Dm7 G7 G7 C C7 F Fm6 Dm7 G7 C6"
"""Its last two beats lead on: to C7 before the middle, to G7 before the beginning."""
CHORDS_B = "F F F#o F#o C C A7 A7 Dm7 Dm7 Fm6 Fm6 C D7 G7 G7"
CHORUS = f"{CHORDS_A} {CHORDS_A2} C7 {CHORDS_B} {CHORDS_A2} G7".split()
CHORDS = CHORUS * 3
TONES = {"C": (0, 4, 7, 9), "C6": (0, 4, 7, 9), "C7": (0, 4, 7, 10), "Am": (9, 0, 4, 7), "Dm7": (2, 5, 9, 0), "G7": (7, 11, 2, 5), "F": (5, 9, 0, 2), "Fm6": (5, 8, 0, 2), "A7": (9, 1, 4, 7), "F#o": (6, 9, 0, 3), "D7": (2, 6, 9, 0)}
"""From the root up: the root, the third, the fifth and whatever else."""

# --- The second time round: the guitar
SOLO_1 = ("E4+G4:.5. r:.5 E4+G4:.5. C5:1^~ A4:.5 r:1  r:1 C5:.5 Eb5:.5~ E5:1 C5:.5 A4:.5  D5:1^ C5:.5 A4:1. r:1.5  r:.5 B4:.5 D5:.5 F5:1^~ D5:.5 B4:.5 G4:.5"
          "  C5+E5:.5.^ r:.5 C5+E5:.5. r:.5 Bb4+E5:.5.^ Bb4+E5:.5. r:1  A4+F5:1^ r:.5 A4+F5:.5. Ab4+F5:1^ r:1  G4+E5:.5. r:.5 G5:.5 E5:.5 C#5:1~ A4:.5 r:.5  D5:.5 F5:.5 D5:.5 B4:1^~ G4:.5 r:1")
"""He leaves holes: the others are to be heard in them."""
DECK = "G5:1.5^ F5:.5 E5:1. D5:1.  C5:1. D5:1. E5:1. C5:1.  D5:.5 E5:.5 F5:.5 D5:.5 E5:1.5^ D5:.5  C5:1 B4:1 C5:.5. r:1.5"
SOLO_2 = DECK + ("  E5:1^ D5:.5 C5:1^ Bb4:.5 C5:.5 A4+F5:1^  r:1 A4+F5:.5. Ab4+F5:1^ C5:.5 r:.5  r:.5 D5:.5 F5:.5^ D5:.5 B4:.5 G4:.5 C5:1.5^~  r:.5 G4:.5 A#4:.5 B4:.5 C5:.5. r:1")
ANSWER = "r:.5 G5:.5^ E5:.5 C#5:.5 A4:1~ G4:.5 E4:.5"
"""What the guitar says in the bar in which the tune takes a breath."""
RIFF = [64, 64, 65, 65, 64, 65, 64, 65]
"""One note a bar for whoever stands behind a solo; twice in it, short and then long."""

PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def midi(name: str) -> int:
    pc = PC[name[0].upper()] + name.count("#") - name[1:].count("b")
    return 12 * (int(name[-1]) + 1) + pc


def line(text: str, start: float = 0) -> list[tuple[list[int], Fraction, Fraction, str]]:
    """What is written as notes: which, from which beat to which, and how."""
    out, at = [], Fraction(start)
    for token in text.split():
        what, how = token.split(":")
        digits = how.rstrip("^.~/v")
        marks = how[len(digits) :]
        if digits == "":  # `.5.` loses its last dot to the marks, never its first
            raise ValueError(token)
        long = Fraction(1, 3) if digits == "t" else Fraction(digits)
        if what != "r":
            out.append(([midi(n) for n in what.split("+")], at, at + long, marks + ("t" if digits == "t" else "")))
        at += long
    return out


def beats(text: str) -> Fraction:
    return sum((Fraction(1, 3) if (d := t.split(":")[1].rstrip("^.~/v")) == "t" else Fraction(d) for t in text.split()), Fraction(0))


for name, text in {"A1": A1, "A2": A2, "A2B": A2B, "A1C": A1C, "A2C": A2C, "B": B, "SOLO_1": SOLO_1, "SOLO_2": SOLO_2}.items():
    assert beats(text) == 32, f"{name} is {float(beats(text))} beats long"
assert beats(ANSWER) == 4
assert len(CHORDS) == BARS * 2


def pushed(beat: float) -> bool:
    """Whether everybody comes down together here, an eighth before the bar, with the tune: in every second eight bars, and in all of the last time round."""
    bar, part = divmod(beat, 32)
    return part in (3.5, 11.5, 19.5, 27.5) and int(bar) % 4 != 2 and (int(bar) % 4 in (1, 3) or int(bar) >= 8) and not 224 <= beat < 240


def chord(beat: float) -> str:
    return CHORDS[int(beat // 2) % len(CHORDS)]


def under(note: int, beat: float) -> int:
    """The second voice: the next note of the chord at least a third below."""
    tones = {(t) % 12 for t in TONES[chord(beat)]}
    low = note - 3
    while low % 12 not in tones:
        low -= 1
    return low
