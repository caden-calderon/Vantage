# Seen by a person (2026-12-23)

One walking body (`src/core/gait.ts`), seen two ways (`src/core/gaze.ts`, `src/scenes/bridge/lens.ts`): **eyes** and **video**.

## What the body does, and why
- **Cadence** is 1.9 steps/s x (speed / 1.35)^0.46. That fits a treadmill study: 1.4 Hz at 0.6 m/s, about 2.0 from 0.8 to 1.8, 2.5 at 2.2.
- **Head height** swings 5.4 cm at a walk and 8.1 cm when brisk (a phone in the hand, 3.8 and 5.7), lowest as the foot lands.
  Published figures for a walk are about 5 cm up and down and as much side to side; here 4.9 cm sideways, once per two steps.
- **Gaze** counter-turns against the bob, as heads and eyes do above 1.2 m/s, so the point looked at holds still and near things slide.
  The distance comes from where the view meets snow, railing or haze (`sight.ts`).
- **Weight:** half a second to get going, 0.7 s to stop from a walk and 1.2 s from a brisk pace, a last step that brings the feet together, slower uphill,
  eyes dropping 1 degree for the first steps, breath that stays quick after a run.

## Comfort rules, checked by `scripts/plot-motion.py`
Roll under 0.4 degrees; under 0.03 degrees of gaze motion above 3 Hz; mouse look is never filtered, only added to;
`prefers-reduced-motion` cuts all added motion to a quarter.

## What the reference clips measure
| | clips | video look |
|---|---|---|
| shake left by the stabiliser, rms | 0.03 to 0.14 degrees, strongest at 0.2 to 1.4 Hz | 0.02 to 0.07 degrees, at 0.9 to 2.6 Hz |
| brightness drift | 5 to 10 % over one or two seconds | about 5 % walking; 20 % on a fast pan, settling in a second |
| burnt-out red | 0.1 to 0.8 % of the frame, cream not white | 0.7 % |
| darkest 1 % (of 255) | 1 to 14 | 45 |

Snow with little contrast is wiped out by the phones' noise reduction, so the video look averages neighbours that nearly agree.
The darkest tones stay lifted on purpose: the scene's exposure was already right.

## What makes Bodycam and Unrecord read as footage
Exposure that lags, clipped highlights, a lens that bends and softens, a view with its own inertia, no sharpening. The fisheye, chest
mount, overlays and compression blocks are what make them police cameras, and are left out here. Found only in developers' and
press descriptions, not measured.

## GPU time at 1680x945 on the T550
Against the version before, runs alternated: eyes +0.2 ms, video +0.7 to 0.8 ms (12.3 before, 12.5 and 13.0 at hero).

## Trap
Drawing the exposure meter before the frame added 1.0 ms to the measured GPU time; after the frame it is free. It reads the glow of the frame just drawn.

## Sources
- Hirasaki, Moore, Raphan, Cohen 1999, walking speed and head movement: https://link.springer.com/article/10.1007/s002210050781
- Head motion over a day, 1.86 Hz on average: https://pmc.ncbi.nlm.nih.gov/articles/PMC6558158
- Simulated head bob (4.4 cm at 1 Hz, 2.2 cm at 2 Hz) helped the feeling of moving without more sickness: https://pmc.ncbi.nlm.nih.gov/articles/PMC5965835
- Bodycam: https://www.pcgamer.com/games/fps/bodycam-is-out-now-and-feels-more-like-a-horror-game-than-a-competitive-shooter
