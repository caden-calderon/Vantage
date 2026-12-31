# The neighborhood

Christmas Eve, very late, in a suburb of the 1990s or 2000s as someone who was eight then remembers it. Every light is on, snow falls, nobody is anywhere. One of the places in
[Vantage](../README.md). Every command and path here is from this folder.

## Run
```sh
pnpm install
pnpm play    # opens on the NVIDIA GPU, port 5230
```
Click to look around, WASD or arrows to walk, Shift for a brisker pace, L for the little lamp on the camcorder, M for music, Esc to let go of the mouse. Best with headphones.
It is seen through a camcorder of the time; the wheel zooms, up to twelve times. V changes to your own eyes and back. Shift+V puts the tape between black bars, 4:3 as it was, and back. Eight houses have their doors open, and most of them a back door too: go in, and out again behind. Two have an upstairs.

You can go anywhere: up to the windows, over the pond, into the woods. Keep walking through the trees and see where you come out.
Once or twice in a visit the power goes by itself, while you are outside among the houses.

| Key | What it does |
|---|---|
| L | The camcorder's lamp. Try it in the dark house, and toward the trees |
| 1 | The power goes. It comes back, house by house |
| Wheel | The camcorder's zoom |
| V, Shift+V | Your own eyes; the tape full screen or 4:3 |
| 2 | Something passes over. It also does so by itself while the street is dark. Look again afterwards at what was left out for him |

Address switches: `?at=park` (or street, show, tree, woods, hill, lamp ...) to start elsewhere, `?look=eyes` (or `wide`, or `video` for 4:3), `?zoom=0.5`, `?px=1.2` (megapixels drawn), `?cut=20` (the power goes after so many seconds outside), `?been` (he has been already), `?flakes=`, `?steps=`, `?fog=`, `?msaa=`.

## The world is built, not drawn
`public/world/` (about 190 MB) is made by the steps below. It is in git, so a fresh clone runs at once; since every new version stays in the history for good, commit it when a round of work is done and not after every try. After changing any of the parts:
```sh
uv run tools/plan.py                                        # road, lots, trees, the lie of the land: plan/, and a drawing in out/plan.png
uv run tools/kit/textures.py                                # every material's texture, from the free ones listed in docs/research/assets.md
tools/blender.sh -b --factory-startup -P tools/houses/build.py -- show       # likewise tools/props/build.py, tools/trees/build.py
tools/refresh.sh                                            # arrays out of Blender, and the pack; LIGHT=1 before it also works out ground and air anew
tools/home/publish.sh ladder                                # a house one can walk into, `ladder`, `grandmother`, `blue`, `couple`, `dark`, `engineer`, `candles` or `party`, from its rooms to the page; FINAL=1 before it for light without grain (10 to 15 minutes)
tools/bake.sh [NAME ...]                                    # the light on houses and things
CLASH=1 tools/home/publish.sh ladder                        # any builder with CLASH=1 also writes down what stands in what and what touches nothing (tools/kit/clash.py)
uv run tools/stands.py                                      # the same for what stands about in the yards and on the street
```
Who lives in which house: [docs/STORIES.md](docs/STORIES.md). How the parts fit together: [docs/PLAN.md](docs/PLAN.md). How to furnish another house to walk into: [docs/ROOMS.md](docs/ROOMS.md). Where it stands: [docs/HANDOFF.md](docs/HANDOFF.md). Facts, assets and measurements: [docs/research](docs/research).

## Look and measure
```sh
pnpm check && pnpm dev &
scripts/four.sh out/r01 hero park tree woods                # views on one sheet; a view is a name or x,z,yaw,pitch
node scripts/shoot.mjs out/r01 1280x720 c=walk@street@90    # a moving shot, frame by frame
scripts/flashes.sh out/r01/c                                # looks for one-frame flashes in it
node scripts/parts.mjs hero                                 # what each part of the picture costs
uv run scripts/survey.py out/r01 LIST                       # every view of a list from one page load, on sheets of six
node scripts/body.mjs; node scripts/stairs.mjs              # walks about indoors for a while and says how often a body gets stuck; up and down the stairs
node scripts/smoke.mjs                                      # the page as a visitor gets it: walking, every key
node scripts/listen.mjs                                     # the sound, as WAVs and spectrograms
```

## Film and photograph
Takes are written down in `film/takes.mjs` (where one stands, walks, looks and zooms, by the second), films in `film/cuts.mjs`. Both are drawn offscreen, every field of the tape, with the sound that belongs to it.
```sh
DRAFT=1 node scripts/film.mjs out/film/draft wide lamp pond     # small and quick, with a sheet of pictures; shapes are wide, tape (4:3) and tall
node scripts/film.mjs out/film/final/wide wide lamp pond        # 1440 lines, 60 fields a second
JOBS=2 node scripts/film.mjs out/film/photos tape still         # the photographs, 4K; still:pond for one
node scripts/listen.mjs out/film/music tune-tree                # the tune; copy it to out/film/final/tune.wav
node scripts/cut.mjs out/film/final out/film/done               # the films, ready to post
```

## Sharing
`scripts/share.sh VERSION` puts the page as it is now behind the link that is already out; `--dry` only builds and tries it. The link is a Cloudflare quick tunnel to this machine, kept up by two user services, so it ends when the machine does and has a new address after a restart:
```sh
systemctl --user status vantage-share-files vantage-share-tunnel
# from nothing: out/serve_share.py hands out out/share on port 5291 and tells browsers to ask each time (Cache-Control: no-cache)
systemd-run --user --collect --unit=vantage-share-files "$(readlink -f "$(which python3)")" -I "$PWD/out/serve_share.py"
systemd-run --user --collect --unit=vantage-share-tunnel "$(nix build --no-link --print-out-paths nixpkgs#cloudflared)/bin/cloudflared" tunnel --no-autoupdate --url http://127.0.0.1:5291
journalctl --user -u vantage-share-tunnel -o cat | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' | tail -1
```
