# Things that answer to a visitor

Nobody is made to wait (docs/HOW-WE-WORK.md, "A house is not rushed"). What changes in a house changes because of where somebody walked. The builder says what, in the house's own build script; the page does the rest (`src/world/deeds.ts`). Works in every inside (`HOUSE_in`), costs next to nothing, any number up to 64 a house. Asset axes, metres and degrees.

```python
a.deed("flash", (1.05, 4.5, 6.3, 7.62), on="leave", flash=((3.6, 5.0, 1.6), (3.6, 7.4, 1.0)))   # once, when the visitor leaves that rectangle; a photographer's lamp goes off, from where, toward what
a.deed("up", (-1.65, 0.18, 1.15, 6.1), on="enter", upper=True)                                   # comes onto the landing
a.deed("back", (-6.2, 0.18, -1.7, 7.8), on="enter", after="up")                                  # and then into the library again
a.piece("case", (-1.8, 5.4, 0.75), (-1.4, 6.6, 3.1), "swings", when="up", hinge=(-1.75, 5.4), turn=95, takes=2.5)
a.piece("crown", lo, hi, "goes", when="flash");  a.piece("photo", lo, hi, "comes", when="flash")
a.piece("tick_ladder", lo, hi, "comes", when="been:ladder")                                      # the visitor has stood at that door tonight (3 m), or gone in
a.piece("grain_ladder", lo, hi, "burns", when="lit:ladder")                                      # there while that house has light, also through the power cut
```

- **Another house, and he who passes over** (round eight): `when`, `until` and a deed's `after` also take `"HOUSE/deed"`, a deed of another house, and `"flown"`, once he has passed over tonight (`onGone` in omen.ts; a power cut brings him). `a.deed("back", BOX, after="flown")`; `a.piece("mugs", lo, hi, "comes", when="dinner/upstairs")`.
  Something that goes and later comes back is two boxes. A deed with an `after` is done only by stepping in anew once that is true: who stands in the box already has to leave it first.
- **A box holds the thing whole and cuts through nothing.** `tools/pack.py` leaves the piece out otherwise and says so ("PIECE LEFT OUT"): look at what it prints. Leave a millimetre round it; put a thing on a shelf a millimetre over the shelf.
- **A lamp that blinks until something is done:** `a.piece("red", lo, hi, "blinks", when="flash")`, a `lit` lens over its dead twin.
- **Light that falls out of what swings open:** an asset of its own, `HOUSE_spill` (as `dark_glow` is one): sheets of `lit` a millimetre or two over the floor and walls it falls on, tint its colour, alpha how bright, fading to nothing at its edges. The page adds it as the piece opens and takes it away in a power cut.
- **Something that comes and later goes:** `a.piece(..., "comes", when="out", until="up")`. Of two boxes that share a spot the first wins, so give each its own. A deed may be named several times with different boxes: any of them does it.
- **Build it as it is before the deed** if it swings, where it will be if it comes. Light is baked with everything in its place, so what comes later should be small, or lie where its shadow does no harm. Behind something that swings open the room is baked as if it were shut: light the inside by lamps of its own, and tell the parent if light should fall out through the gap.
- **Solids inside the box go with it** (`solid_box` and the others): they swing, come and go. Floors do not: lay the floor under a shut door as well.
- `lit:` is for a piece with nothing else in its box, for example a grain of a bulb over its dead twin.
- **Sound:** every deed is told to the ears by house and name (`Sound.deed`). Say in your `for_the_parent.md` what is heard, and where.
- **One who runs through should already have set off the first of them;** one who comes back finds the rest.
- **What `goes` or `comes` has thrown its shadow into the baked light long before.** Something large is better moved: `swings` about a hinge 20 m away is a push of half a metre. Its old shadow stays on the wall: put it where that is small, or means something (her coat in `blue`).
- **To begin blinking:** a `blinks` whose `when` never comes true, under a dull lens that `goes` at the deed.
- Two boxes must not overlap when one goes and the other comes. A box is asked of corners only: a long triangle may pass through it. Clear glass is a mesh of its own and does not answer.
- **What `goes` leaves its baked shadow too.** Let it stand on something that stays and is darker (a board, a mat), but not black: on tape a black round reads as a hole.
- **Ask the boxes before a bake:** build the rooms alone, export, `out/v6/nineties/boxes.py`: a minute instead of a quarter of an hour.
- **Something that has to be well lit where another thing stood before it:** bake it elsewhere, in a shut closet under a lamp hung like the one it will stand under, and let the deed swing it across, light and all (the eaten supper in `ladder`, `tools/home/tonight.py`; recipe in `out/v6/nineties/for_the_parent.md`).
