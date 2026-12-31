# Round six: houses one wants to stay in (from 2026-12-27, midday; Caden is at work and looks in on his phone)

He has seen two films of v5, not walked it. His words: "keep pushing on the new houses and backyards. Improving the interiors, get people to want to spend a good amount of time in each house, I think we are capturing that 90s vibe but let's keep pushing on that too"; "making them more interesting, improving low poly looking objects".
On age: "for the most part older people houses stay a bit older. I go to my grandparents house today and it looks 90s, just has some items that are modern." On voices: "Yeah let's try it out", with ElevenLabs.
Restore point: `out/versions/v5-1227-day` (sources), `out/versions/v5-0810` (the packed world). Nothing is committed: only the parent touches git, and only when he says so.

## What this round is for
1. **Something to come back for, in every room.** A room that has been left is not quite the same when one returns: three or four small steps, each set off by where one went (docs/DEEDS.md), never by a clock. The pattern is the clay man in `ladder`. Each step is a thing somebody could have done, seen without being pointed at.
2. **Houses that know each other.** What one finds in one house explains something in another. No text says so.
3. **One place in each house to stand still:** a seat by a window, a radio, something slow. It has a sound of its own and a view that was composed.
4. **1996.** Young households live in it. Older people's houses stay as old as they are and have two or three things from it, bought late or given by a child, standing a little wrong among the rest (a cordless telephone on a crocheted mat). All of it invented: no brands, no real characters.
5. **Light in islands.** No room under one even yellow: a pool, a dimmer part, and something at the edge. Then shine on tile, enamel, varnish and glass; then wear.
6. **Shape.** `tools/corners.py` on the whole house first, worst first; besides, look yourself: it counts mitres as curves and misses clumsy outlines.
7. **Yards that lead one on:** a way out from the door, something halfway, something at the end, and from there a composed view back at the lit house.
Everything in docs/HOW-WE-WORK.md, ROUND4.md "Rules" and ROUND5.md "Rules" holds.

## Who does what
| Name | Files | Folder |
|---|---|---|
| blue | `tools/blue/`, `tools/backs/by_blue.py`, `blue.json`, `blue()` in `tools/houses/homes.py` | `out/v6/blue` |
| couple | `tools/couple/`, `tools/backs/by_couple.py`, `couple.json`, `couple()` in `homes.py` | `out/v6/couple` |
| nineties | new `tools/kit/nineties.py`, one new picture sheet `nineties` (only its own lines in `kit/palette.py`, `prints.py`, `textures.py`), `tools/home/` | `out/v6/nineties` |
| voice | `src/audio/`, `tools/audio/`, `public/audio/` | `out/v6/voice` |
| parent | `src/` but for `src/audio/`, `pack.py`, the rest of the kit, `docs/`, the hidden room in `tools/candles/` | `out/v6/parent` |

## Rules of this round
1. **The machine:** all 16 threads are ours today (the wrappers `~/.cache/vantage-agents/cpu` and `gpu` know). Four agents share it: go through the wrappers, one Blender or one look each at a time, single commands under about a minute; the card takes one job at a time and one browser (4 GB).
2. **No agents of your own.** Whole and published first, polish after. LOG.md as you go, so that somebody else could go on.
3. **Publishing:** build and look in your own folder; then `tools/home/publish.sh HOUSE` for your own house, by yourself. A new picture sheet must be packed (`uv run tools/pack.py textures`) in the same go, or the page does not load.
4. **Judge it on the page, on tape,** as somebody who walks in: `scripts/four.sh`, and for whatever changes, a film: `node out/v5/morning/film2.mjs` with takes like those in `out/v5/morning/takes2.mjs` (copy both to your folder). `JOBS=1 DRAFT=6`; indoors the third number of a place is the floor's height. A deed nobody has seen happen on the page does not count as done.
5. **Speed:** no more than 0.5 ms a frame over what the house costs now, at 1680x945 (`time@` in scripts/shoot.mjs). Take triangles from where nobody gets.
6. **Report,** at most 40 lines: what one now stays for, each change that answers and how to set it off, what was made anew, triangles and ms before and after, best pictures (paths), what is weak, what you have not looked at.

## Blue: the telephone
The house whose story came across least: a stranger did not understand that she is gone. In the kitchen, by the wall telephone, stands **an answering machine**, his one modern thing. Nobody has changed the message on it, and it is her voice, light, a little amused:
"Hello! You have reached the two of us. Either we are out, or one of us is playing and the other one is pretending not to hear the telephone. Leave us your name."
Set off by steps, once a visit: one has been in her music room and comes back into the passage or the kitchen. The telephone rings twice, the machine takes it, she speaks, the tone; **then nobody says anything.** Some breath of a line, snow, far off the hum of a lamp; a coin drops; the receiver is hung up. A red lamp blinks from then on.
And who is not at home tonight, candle lit, plate used, shovel left in mid-path? A line of a man's prints leaves the back or the front of the house and goes to **the payphone in the park** and back: he rang from there to hear her. Nothing says so.
- *blue* builds the machine (shape from its own hand or from `nineties.py`, whichever is there first), deeds `music` (enter her room) and `call` (enter passage or kitchen, after `music`), piece `message` that blinks or comes, the prints in `blue.json`, and names the sound's place: `a.sound("answering", ...)`.
- *voice* makes the voice, the ring, the machine, the line, and plays them when told `blue/call`.

## Couple: the radio
In their kitchen a small radio plays low: a man alone at a local station on Christmas Eve, calm, half asleep: the snow, which roads are shut, who has called in to greet whom, a record he likes. No real place, station, person or song; the greetings can be to people on this street, by first name at most, so that who has walked elsewhere knows them.
It is heard as one enters the kitchen and keeps its place while one is elsewhere in the house (one voice, one spot, through walls duller). Four to six short pieces with quiet between, in an order that does not repeat within a visit. *couple* builds the radio and names it `a.sound("nightradio", ...)`; *voice* makes it.

## Voices
ElevenLabs: at most **50,000 credits in all** (Caden, 2026-12-27, evening: "Feel free to use up to 50,000 don't want you to limit yourself"), counted in the LOG by characters sent. The key's place is `~/.config/vantage/elevenlabs_api_key`: read it from there at the call, never copy, print, log or commit it, never put it in the page. Only stock voices from their library, never the likeness of a real person or of anybody in his family. What ships is finished files in `public/audio`, with an honest line in CREDITS.md (synthetic, made with ElevenLabs).

## Came in
- **parent, the hidden room's power cut:** the model's bulbs were dimmed by the wires of the house they stand in, so none could burn before the teachers had light again (`solids.ts`, `lit`). They hang on their own houses' circuits now (`Deeds.wires`), and while one stands before them that house comes back last (`Deeds.watched`, `Power.cut`'s `last`). Seen on film: one window after another in the dark, then the room.
- **voice:** both on the page (blue's call, the couple's radio), 2,373 of 3,000 credits. Films record deeds now (`film.ts`), so their sounds are heard. The stock voices are withdrawn on 2026-12-31: takes kept in `out/versions/voices-elevenlabs`. Weak: she sounds 38, not 58; the open line was taken for rain before the last mend. For Caden: clips in `out/v6/voice/clips`.
- **voice, second lot:** her greeting by an older voice, whole; the open line without rain; the recording in the grandmother's receiver (one metre from it); two calls on the signalman's radio, before and after one has been in his garden; twelve pieces of night radio. 16,004 of 35,000 credits. Spare takes with a list: `out/versions/voices-elevenlabs/LIST.md`. Open: Caden's choice of her voice and of the footsteps.
- **blue** (18:17): the call, coat, piano and table that answer, pools of light, a yard with bench and hive and a view back; 229,600 triangles, same speed within 0.1 ms indoors. Looked at by the parent on film: accepted. The payphone's receiver hangs on its hook now (`park.py`), as he hung up, and it can ring after a power cut. Open: a soft answer of the strings at the low chair in her room (*voice*); a jar in each of the four other houses.
- **voice, third lot:** her piano's open strings answer a step in her room, one true note once after the key is mended; `couple/listen` tried by walking. How loud the strings are: `STIRRED` in `src/audio/tuner.ts`.
- **parent:** the payphone hung up, published; the honey jars seen on film: one goes for each neighbour, its dark ring stays on the worktop.
- **couple, first lot** (18:47): kitchen with the radio, cot, bolt, pencil line and mug that answer, K and D on hooks and frame; 298,572 triangles. The carport's roof had stood in two ceilings. Second lot under way: 1996, the living room from the door, weak spots, speed.
- **Two traps for whoever delegates:** a builder ends its turn while a publish still runs, and that comes in as "completed": read the report, not the word. And builders do not see each other's reports: `couple` thought the radio was mute an hour after it spoke. Tell them.
- **parent:** the couple's climbing tree with its lantern is on the page and looked at (`out/v6/parent/tree/sheet.png`); air and everything out of doors relit.
- **nineties, ladder** (18:45): the strip of film, present, supper, glass, receiver, the sink to stand at; doors no longer orange; things of 1996 for everybody in `tools/kit/nineties.py` (list: `out/v6/nineties/THINGS.md`). 455,667 triangles, same speed. Looked at by the parent: accepted. Open: the black trivet that stays under the supper reads as a hole.
- **voice, ladder:** the receiver breathes until one looks in, paper and scissors, foil, a finger on wet glass; all set off by walking. Weak: the finger was taken for a mouse before the last mend.
- **voice, couple:** mallet, bolt and mug from the next room, once each, set off by walking. The mug is still a little near (`loud` in `src/audio/things.ts`).
- **ladder, last** (19:25): an eaten plate in place of the black trivet, baked in the shut closet and swung across by the deed; 457,289 triangles. Done.

# Second pair: `dark` and `engineer` (from 2026-12-27, evening)
Caden on the film of `blue` and `ladder`: "video is fire too love the voice mail audio, good idea". What he liked is a voice that somebody left behind, met by walking, that explains nothing and changes how one sees the house. Everything above holds, goals and rules alike.
| Name | Files | Folder |
|---|---|---|
| dark (the builder of `blue`) | `tools/dark/`, `tools/backs/by_dark.py`, `dark.json`, `dark()` in `homes.py` | `out/v6/dark` |
| engineer (the builder of `nineties`) | `tools/engineer/`, `tools/backs/by_engineer.py`, `engineer.json`, `engineer()` in `homes.py`; `tools/kit/nineties.py` stays his | `out/v6/engineer` |
| voice | as before | `out/v6/voice` |

## Dark: the tape
The best story on the street and the hardest to read: a stranger took it for a death and did not see that he painted the cards for her. **On the timer that switches the kitchen's lamp hangs a second plug: a small flat cassette recorder,** on the counter or the little table. He made it for her when she still lived here: whenever the lamp came on, his voice told her where she was. He left it plugged in, as he left the lamp. So when the bulb goes on, a key that has been held down for a year engages, and an old man, close to the microphone, unhurried, says something like:
"Good morning. It's all right. You're in the kitchen. The cups are behind the door with the cup on it. ... I'm only in the garage."
And later rounds, others of the same kind; then the lamp goes out in the middle of a sentence and takes him with it.
- It answers to steps as the lamp does (`Power.tick`): one who comes into the kitchen or back into it hears it begin; nobody waits for it. Never twice the same piece in a visit; when all are said, only the tape's hiss runs while the lamp burns.
- He never says that she forgets, never her name, nothing sad. He is practical, warm, a little shy of the machine. It must be possible to smile. "I'm only in the garage" is what one carries out there, to the unfinished portrait.
- *dark* builds the recorder and its lead into the timer, a cassette with a small painted card for a label (no word), and names the place `a.sound("tape", ...)`. *voice* writes and makes it; his voice is about 72 and may not be mistaken for the man on the night radio. The timer's tick and clack stay.
- The house keeps its rule: no other sound, no light, glass, tree or gift. 1996 has not come here: he left in November of last year.
- For the rest: the first look from the front door, his portrait and the nine cups by the light there is, the greenhouse and her walk into the trees as a yard that leads on (halfway something, at the end something, and a view back), rooms that answer: small, and by nobody's hand; here only light, snow and tape may change anything, for nobody has been here since he left.

## Engineer
A stranger understood the railwayman at once and missed the wife: two people who share a house by eight hours and talk by train. That is what this round is for.
- **What passes between them** should be seen to travel: what one of them puts on a wagon in one room, one finds in another when one gets there.
- The long bare wall behind the coach seat; the trestle outdoors that is nearly black; pools of light instead of one yellow; shape as everywhere.
- **Older people, 1996 at the edge:** two or three things, bought late or given by the grown son, a little wrong among the rest (`nineties.py`).
- The upstairs stays shut: she is asleep there. That may be heard or seen a little more, never opened.
- Frames: this house has the slowest of the street (up to 9 ms and more at the railway). Give back before you add.
- **voice, `dark`:** seven pieces on a tape, always in the same order (`out/v6/voice/TAPE.md`), 20,901 credits in all. **parent:** who steps back into that kitchen has the lamp on again after eight seconds of dark at most (`Power.wake`).
- **page:** the engineer's train carries what one of them sends the other (`LOADS` in `rail.ts`, assets `engineer_star`, `engineer_packet`); written by the builder, read and applied by the parent, not yet seen on the page.
- **couple, second lot:** the living room composed from the door, a borrowed recorder with the wedding on its one cassette, prints on the floor, a monitor that is already on; dark patch gone (the carport's snow); 294,918 triangles, no slower than before in any room (measured in turns at one clock). Open: the jumps to 33 ms are the pass `solids` costing three to six times as much for a few seconds, in the old world too, cause unproven (the driver?); the view out of the back door costs 12.3 ms, not compared.
- **voice, last lot:** the old recordings beat generated effects blind, all five; the tape's words plainer, the signalman's calls anew, the night radio one man on one night (eleven pieces); `dark/draught`. 41,573 of 50,000 by our count (high: theirs is lower). No further rounds of voice unless Caden asks. Open: the mug's shadow lies on the couple's worktop before the mug does.
- **dark, first lot:** recorder on the timer, shop readable without the lamp, board that dries and card that falls, her door, snow further in, the rope on to a bench; 268,100 triangles, same speed. Law of the house: what he left tonight goes, what he left a year ago stays. Second lot: a window on the hill, the drift, the first look, the shop's one patch of light.
- **engineer, first lot:** the post by train both ways (star to his bench, packet to her plate), sent by whoever walks out of a room; the model board of his tower as a map of the house on the long wall; the trestle can be seen; 283,515 triangles, no dearer. Last lot: the kitchen's light, curtains, power cut.
- **couple, last:** the mug comes without its shadow before it (baked in the furnace closet); the view out of the back is no dearer than it was; the recorder blinks 12:00, the monitor comes on. Done but for a label on its next publish.
- **voice, `engineer`:** a relay click when a lamp on the board changes, a bed upstairs once, the engine fades when it is put elsewhere. **page:** films write down where the train is, so it is heard in them.
- **couple: done for the round** (the tape says US).
- **21:35, Caden is home and walks it.** Page test before: median 16.7 ms, p95 16.8, no errors; the window on the hill (`hill.ts`), the shop's one patch of light and the engineer's kitchen looked at. Builders stand still until he is through. Open: the first look into `dark` is still dim; `dark` has 322,000 triangles, its speed and walking test not run; clocks, platform and the red lamp in a power cut at `engineer` not seen since the last publish.
- **22:12, lag:** he had spikes on leaving a house. `src/core/lag.ts` (dev only), `scripts/lag.mjs`, `lag_map.py`, `doors.mjs` made to find them; cause still open.
- **22:50, lag, the cause:** Caden's screen runs at 100 Hz, so the page drew up to 100 pictures a second; the T550 went to 88 C and slowed itself from about 1,500 to 750 MHz, and nearly every late frame was the card being busy. The page now draws 60 at most (`?fps=0` all, `?fps=N` another number): at 100 ticks a second 59.9 pictures are drawn, in uneven steps of 10 and 20 ms. The lamp costs nothing measurable (parts test, one view at `party`). Not yet confirmed on a real walk. The report leaves out frames of a window in the background.
- **feedback:** `scripts/feedback.mjs`, http://localhost:5240, for Caden's screenshots and comments.
