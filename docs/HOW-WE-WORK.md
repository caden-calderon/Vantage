# How we work

What has been learnt about making places in Vantage, for any scene and any session. Paths are from the scene's folder (`christmas/`) unless said otherwise. A scene's own facts live in its `docs/HANDOFF.md`; a round's plan and owners in `docs/ROUNDn.md`; this file holds what stays true after a round is over.
**Keep it alive:** part 8 says when and how to change it.

## 0. What comes first when two things pull apart
1. A steady 60 frames a second on Caden's T550 (1680x945). "Any and every vantage project should be using my t550": what is opened for him is opened with `pnpm play`, which every scene has, and `nvidia-smi` must then name that Chrome.
2. It makes sense: consistent, logical, usable by a person. Nothing floats, sinks, pokes through or stands in the way.
3. Its shape is right.
4. The story of whoever lives there.
5. Memory of the browser. Then loading time, and last the size of the download.

## 1. Where detail goes
Make it real first, then film it: the camcorder is convincing when what stands before it is a real room, not when the room is made for the tape. What the tape tells us is where work is wasted.
1. **The order.** Shape, then light and contact, then shine, then large wear (the worn path in a carpet), and fine surface last of all. Nothing further down is begun while something further up is still wrong.
   - *Shape:* outline, thickness, how it swells, sags, folds and leans. A corner on something round is the first thing one sees, on tape as well.
   - *Light and contact:* it touches what it stands on, throws a soft shadow, a lamp glows where its bulb is. Nothing floats, nothing sinks.
   - *Shine:* the material that throws the room back as its real one does; an edge that catches a line of light.
2. **By how near one can get,** not by how important it seems. The tape keeps 480 lines: 0.6 mm at arm's length, 1.5 mm at 1 m, 5 mm across a room; colour only some 50 across a line, so fine coloured pattern is lost. The zoom is twelvefold, and V is one's own eyes.
   - Within 1 m (tables, shelves at eye height, beds, what stands beside a way): must hold with one's own eyes and zoomed in.
   - 1 to 3 m, never nearer: right in shape, plain in the rest.
   - Out of reach, behind glass, under or behind furniture: an outline and a colour. Take triangles from here and give them to the first.
3. **Measured, not only looked at:** `uv run tools/corners.py ASSET` lists whatever is round and made of too few flats, worst first, with its place (`KIT=folder` for your own build, `--at x,y,z` for one spot). In v4 the worst in all three houses are **curtains** (folds bent by 30 to 45 degrees), then bedding, tubs, basins and lamps.
   Aim: nothing within 1 m of a way more than 1.5 mm off, nothing hand-sized more than 0.8 (`--mm 0.8`). More flats only where it bends: a curtain wants them across its folds, not down its length. Folds sharp by nature (foil, paper) are right as they are.
4. **The last look is through the tape,** plain and zoomed, and once by eye (`QUERY="look=wide"`, `"look=wide&zoom=0.6"`, `"look=eyes"`). A detail that shows in none of the three was not worth making.
5. All of it inside 60 frames a second.

### How old a house is
Caden, 2026-12-27: "for the most part older people houses stay a bit older. I go to my grandparents house today and it looks 90s, just has some items that are modern." It is 1996, but a house is as old as the day its people last furnished it: write that year down for each. Young households live in 1996; older ones have two or three things from it, bought late or given by a child, standing a little wrong among the rest. What makes the decade is what is in use (a tape with a handwritten label, an answering machine, a cord across the floor), not a poster about it.

## 2. Pictures made by a machine
Whoever designs something may use Codex's built-in image generation, and should where it helps to see a thing before building it: a room's mood and layout, how an object is really put together, a wreath from the side.
- **Never describe a thing in words alone: show what we have.** Caden, 2026-12-27: pictures asked for in words "don't help them and are slop". `scripts/imagine.sh OUT.png "what it is, and what is weak in it" SHOT.png [REFERENCE.png ...]` hands your own render over
  and gets **the same view back as if it were real**: same camera, same things in the same places, better made. About 45 s. It writes `OUT.pair.jpg`, ours at the left, the answer at the right. Examples: `out/v5/parent/ref/engineer.pair.jpg`, `couple.pair.jpg`.
  1. Build it roughly, look at it (`look.sh`, 640x400 or more, sharp, with its real light), and hand THAT over. For one object: a close-up that fills the picture. Say in one sentence what it is and what you find weak.
  2. Go through the pair and write down five to ten differences in words of making ("trees: snow in crumbs on the rows of needles, ours are paper cones"; "floor: gaps between boards, a dull sheen with streaks"), the largest first, in your LOG.
  3. Build those, render the same view, put the three side by side. Did it come nearer? If not, say why.
  4. Second and further pictures are for the look: a room of ours that is good, a detail. For a thing that does not exist yet, hand over the nearest we have, or a grey block model in its place.
  Flat things that ship (labels, photographs) may still be asked for in words, by `codex exec -m gpt-6.2-sol --effort high --sandbox read-only --skip-git-repo-check`, with `-i` a picture of ours whose style they should have.
- **What for:** as reference (nothing of it goes on the page), and, as before, for flat things that are pictures in the world too: photographs in frames, labels, box art, book and record covers, posters, children's drawings, calendars. People in photographs are invented, their faces blurred. No brands, no characters under copyright, no real person, no legible text that tells the story.
- What ships goes through `tools/kit/prints.py`, which is the parent's: put the finished picture (square to its frame, upright) in your own `prints/` folder with a line in your report on where it hangs, and use an existing one meanwhile.
- **As many as the work needs.** Caden, 2026-12-27: "no need to worry about codex limit for image gen ... lets the models use it as needed". No number of pairs and nothing held back. If the limit is used up, go on without and do not wait. This is for pictures only: reviews by Codex still look at the limit first.
- A reference is a proposal, not a plan: what is measured, reachable and fits the story wins over what looks good in it. Generated rooms are too full, too symmetrical and too new.

## 3. Judging what a machine made up
- **Judge it before you believe it.** (Caden: it "can sometimes make slop and hallucinate things that dont make sense or are logical, thats how we end up with things that are not consistent".) The answer knows how things look, not how they work, who lives there or what is in the next room. Both examples above are wrong somewhere:
  in `engineer.pair.jpg` it took broken patches in the road for railway track and laid rails there that lead nowhere; in `couple.pair.jpg` it turned the bay window into a flat one, which the house outside does not have.
  Take each difference by itself and ask, in this order:
  1. **Is it ours?** The plan, the shell outside, STORIES.md, the house's own .md and what other rooms show come first. Whatever moves, adds, removes or changes a thing is thrown out, however good it looks.
  2. **Would it work?** Could it be opened, sat on, plugged in, sewn, lifted; does it hang on something, does the shadow belong to a lamp that is there, was it made that way in 1996 (or 1958)? If you cannot say how it is made, do not build it.
  3. **Is it about making?** Outline, thickness, seam, fold, wear, material: this is what it is good for. Layout, story, number of things, writing, faces, clocks, how machines and tracks connect: it is not, never take these from it.
  4. **Is it worth it?** Seen from where one can stand, on the tape, within the triangles.
  Write in your LOG in two short lists what you take and what you throw out, with the reason. A pair out of which nothing can be taken is a normal result: say so and go on by your own knowledge and by measurements. When you know well how a thing is made, do not ask at all.
  The same for flat pictures that ship: look at them at full size for wrong hands, melted letters, things that run into each other, a season or a decade that is wrong; one that is nearly right is not used.

## 4. A round, from his walk to the next one
1. **He walks and says what he sees,** often with screenshots. Write down every point in `docs/ROUNDn.md`: his words, where it is in the scene, the cause in the code, who mends it. Find the cause before giving it to anybody; a symptom is often not where it shows (the long dark after Santa was a telephone).
2. **Look for the kind, not the case.** For each point ask what else is like it, and whether a script can find all of them: his head in one roof became a clearance map for every house, one bear with corners became `corners.py`. A check that finds a kind of fault is worth more than ten faults mended by hand.
3. **Restore point:** a tag, and what git does not hold into `out/versions/`.
4. **Divide by files,** never two agents in one. One house, one agent. Shared pieces (`tools/kit`, `tools/rooms`) have one owner, who is told when others wait for it.
5. **While they work,** the parent does what belongs to all: the page, the pack, the light, the checks. Looks at first results early, and says at once what is wrong; corrections in the middle are cheap.
6. **Coming in:** read the report, look at the pictures yourself, check the numbers, then publish, then look on the page, then measure the speed.
7. **He gets** a short list of what to try, with what only he can judge first (sound, feeling). While he is there: in the chat. While he is away: the inbox.

### A house is not rushed
Caden, 2026-12-27: "i dont want to rush them and really want to spend time on each one and make it perfect. unique, have a story, something you can spend time in."
- **Two at a time at most,** and the next ones only when these are on the page, looked at and walked.
- **The person first, with him.** Before anything is built: who lives there, what happened tonight, the one thing one remembers, what one finds only on the second visit, how it differs from every house there is. Half a page, shown to him, changed until he likes it.
- **One room as the yardstick,** taken as far as it goes and looked at on the page, before the others are begun.
- **Five to ten easy minutes in each** (Caden), in three layers: what anybody sees in two minutes; what who looks finds in five; what who stays gets in ten. The last changes how one understands the first. Simple on the surface, a little eerie underneath, never horror. It goes on behind the house: `docs/BACKYARDS.md`.
- **Nobody is made to wait.** Caden, 2026-12-27: "dont count on people staying for 5-10 minutes so some of the timed events you have planned in houses or something where you have to wait not sure its the best idea, I want people to want to stay 5-10 not have to". What matters answers to where one goes and what one does: entering a room, leaving it, coming back, looking, shining the lamp. Never to a clock alone. If a clock is part of the story, the visitor's step sets it going. Somebody who runs through in a minute must meet the heart of the house as well; the rest is there for whoever likes it there.
- **How a house answers:** doors that swing, things that come and go, a flash, a tick for every house one has been at: `christmas/docs/DEEDS.md`.
- **Something to stay for:** things that reward looking for a minute, a sound of its own, something that changes or can be come upon late. One who walks through in thirty seconds and one who stays ten minutes should both have had something.
- **A second pass by fresh eyes** after it is finished: a stranger who has read nothing films every room, says who lives there, and only then reads what was meant (the brief that worked: ROUND5.md, `visitor`). What did not come across, and the faults ranked by how soon Caden would see them, go back to the builders in small lots. Then his own walk, before it counts as done.

## 5. What an agent's brief needs
- Who it is, its files, its own folder, what it must not touch. What to read, in order, and which pictures to look at.
- His words, then the cause, then what done looks like, in numbers where there are any (1.5 mm, 5,000 triangles, under a minute).
- Who lives there. An object without an owner comes out as a prop.
- The order of work, and that nobody needs to approve in between; first what others wait for.
- Common rules by reference, not retold: `docs/ROUND4.md` "Rules" 1 to 9, the round's own "Rules", and this file.
- A LOG.md as they go, so that somebody else can go on. A report of at most 40 lines that also says what is weak and what was not looked at.
- Image generation: as needed, and always with a render of ours (part 2).
- **What answers to a visitor has been seen happening on the page,** on film, before it counts as done. The power cut in the hidden room was finished on paper for a whole night, and black on film.
- A new rule in the middle of a round goes to everybody who is running, not only into the file.

## 6. Checks, and what each one finds
| Command | Finds |
|---|---|
| `uv run tools/corners.py ASSET` | round things made of too few flats, by millimetres, worst first |
| `node scripts/heads.mjs && uv run tools/heads.py` | where a visitor's eyes would look into a wall, a slope, a curtain |
| `node scripts/body.mjs`, `node scripts/stairs.mjs` | where a body gets stuck; whether the stairs can be climbed. When it reports a hang, replay that very seed and print where, on which floor and what it wanted before naming a cause: three times out of four it was the test |
| `CLASH=1` before any build, `uv run tools/stands.py` | what stands in what, what touches nothing |
| `node scripts/smoke.mjs` | the page as a visitor gets it: errors, frame times, late frames and what was going on |
| `node scripts/lag.mjs`, then he plays; `node scripts/lag.mjs report` | every late frame of a real walk: where, since what, and whether the page, a shader, the card or the browser held it up; a map beside it. In the page K marks a spot, O shows a sign. Only on the dev server |
| `node scripts/feedback.mjs` (port 5240; `list`, `reply`, `wait`) | Caden's screenshots with a comment and pins on each, and the place it was taken from the walk log (`view:` goes into the page as it is). Answer every one with `reply ID fixed\|question\|later "..." AFTER.png`; "still off" comes back into `list` |
| `node scripts/doors.mjs` | late frames on the way out of every house, walked by itself |
| `scripts/four.sh OUT VIEW ...` | views on one sheet; `HOUSE:x,z,turn,pitch`, z negative into the house, angles in radians |
| `scripts/imagine.sh OUT.png "..." SHOT.png` | the same view as if it were real, side by side |
| `KIT=folder` | makes export, corners and heads read somebody's own build |

A check must be quick, or nobody runs it: under a minute, houses side by side, only what is near enough to matter. When one is wrong about a kind of thing, mend the check.

## 7. Sharing a version with a link
`scripts/share.sh VERSION` builds, tries the page and puts it behind the link that is already out (`--dry` stops before that). Every version's files lie under an address of their own (`/v5/...`): on 2026-12-26 a browser mixed kept files of the old version with new code, and the page died. The link lives as long as this machine is on and its two services run.

## 8. Keeping this file true
- **When:** at the end of every round, whenever Caden corrects how we work, and whenever something cost an hour that a line here would have saved.
- **How:** change the part it belongs to, do not only add to the list below; take out what has turned out wrong; put his words in quotes when they are the reason. One line in the list says what changed and why. If it can be a check or a command, make it that and name it in part 6.
- **Brief from here.** If a brief has to explain something this file does not, it is missing here.

## Learnt, newest first
- 2026-12-29: The laptop's own screen is 16:10, the monitor 16:9. All was looked at in 16:9, and in 16:10 the tape was asked for 500 lines of its 480: the first was drawn out over the top of the picture. What depends on the page's height is looked at in 1600x1000 as well as 1680x945.
- 2026-12-29: Asked for the server, Caden was given a localhost link, and walked on the Intel chip without knowing. Open it with `pnpm play`.
- 2026-12-28: `tools/pack.py` packs as soon as it is imported, without the lock. Whoever needs its functions takes `packer()` from tools/light/world.py. Eighteen stray packs ran beside three publishes because of that.
- 2026-12-28: Before naming a cause, look at what the test looked at: "the depth buffer makes it flicker" was measured in three views that faced the wood.
- 2026-12-27: Caden: new work goes to a fresh agent with a brief, not to a builder's thread that has been idle for an hour or more: waking it reads its whole past again, uncached. That is what LOG.md is for.
- 2026-12-27: Tests ran at 60 Hz and Caden's screen at 100: the page drew far more there, the card overheated and halved its clock, and no test showed it. Ask what screen a place is played on, and read clock and heat over a long walk before looking for a spike in the code.
- 2026-12-27: Light through a window from a low lamp outside: kind `fire` with room "only light"; kind `sodium` shines downward only and ends in a ragged line on the walls. A thin sheet of snow on a floor indoors must not crumble at its rim: through the gaps one sees floor baked black.
- 2026-12-27: The T550 runs at 1000 or 1800 MHz as it likes, and the same view costs 6.0 or 3.9 ms. A number by itself says nothing: old and new world in turns, the clock written beside it (`scripts/bench.mjs time`, `nvidia-smi`).
- 2026-12-27: A voice somebody left behind, met by walking, that explains nothing and changes how one sees the house (her greeting, his tape): what Caden liked best of the round. Few of them.
- 2026-12-27: Tell builders what the others have finished meanwhile; and a builder whose turn ends while its publish still runs is not done, whatever the notice says.
- 2026-12-27: Films (`scripts/film.mjs`): since eight houses are furnished the T550 has room for one browser at a time, so `JOBS=1`. A take that begins indoors needs the floor's height as third number (`candles:-4.3,-4.9,0.75`), or it is filmed from the height of the snow. Draft first (`DRAFT=6`): a view fixed on something near swings wildly as one walks past it.
- 2026-12-27: Houses that are each somebody must not share pictures on their walls: a stranger saw the same farm in three of them at once.
- 2026-12-27: Ideas that came from builders who were told who lives there, and then left alone, were better than any brief: a film that has robbed the whole house, a fourteenth chair, a case in the passage.
- 2026-12-27: Gemini Neon can hear: `christmas/tools/audio/ask.sh "QUESTION" FILE`. One listener's opinion, and it errs; ask blind, with the file's own tags taken out.
- 2026-12-28: What it cannot hear is left from right or front from behind, and it took a hand pushing a tin train for a steady run: measure direction (`christmas/out/v7/sound/ears.py`), look at a spectrogram before cutting a loop, and look for narrow lines when a breath or a wind might whistle (`breath/tones.py` there).
- 2026-12-27: A night of seven agents with helpers of their own ended after an hour and a half at the usage limit. Three or four at once, no helpers, whole and published before polished.
- 2026-12-27: Listen to a new house as well as look at it (`scripts/listen.mjs`, a scenario with a `way` through its rooms). The dark house had no sound of its own indoors, only a warning in a console, because snow lay in its doorway.
- 2026-12-27: When a check says something odd (a body stuck in an empty hall), look at where it thinks it is going before mending the house: it steered at a place behind the wall.
- 2026-12-27: Image generation asked in words gives slop; handing over our own render gives something to hold ours against. Even then it invents (rails in a road, a bay window gone flat): judge every difference.
- 2026-12-27: Corners on round things give a scene away before anything else. The worst were not the toys he noticed but the curtains in all houses, which only a measurement showed.
- 2026-12-27: One mend in the shared piece beats one in each house (`drape.rounder`, `cable` with a floor, `headroom.py`).
- 2026-12-27: Stairs felt wrong because every tread pushed the eyes up by itself. A body goes up in a slope, one foot to a tread (`footing.ts`).
- 2026-12-27: Heavy work for the card (packing a 4096 picture, building shaders, taking reflections) goes in slices, one a frame, once the page is walked in.
- 2026-12-27: A test with an empty cache does not see what a returning visitor sees.
- 2026-12-25: Consistency before beauty: he notices a counter before a refrigerator sooner than a poor texture.
- 2026-12-24: Ask blind reviewers for pairs, not marks: marks hardly move from round to round.
