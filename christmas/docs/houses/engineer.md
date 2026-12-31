# The signalman's house from within (`engineer_in`)

A two-storey house of 1958 one can walk into; floor at z 0.45, ceiling 2.44 above it, kit axes of `engineer` (street at -y, middle of the front door at x 0). All numbers: `tools/engineer/enplan.py`.

## Who
**He** is about 61 and keeps the signals of a railway running. Second trick, three in the afternoon to eleven at night, for twenty-eight years; before that he had the tower at the junction of a branch that was torn up. He came home forty minutes ago. **She** bakes: she is up
at four and out by the back door before five. They share a house by eight hours: when he comes in she sleeps, when she goes he does. So the house has a railway, and the railway is how they talk: what one of them has for the other is put on a wagon and sent.
Their boy, who had the step stool, is grown. He is careful, handy, dry; he labels things because somebody else has to find them in the dark. She is quicker and warmer, and labels nothing.

**What the light in the lawn is for:** signal 207 stood on the branch. It is his "come in, the line is clear" to whoever comes home at an odd hour. One sees it, passes the door, and finds the same thing again three times: a dwarf signal at the foot of the stairs, red, with a crossing arm let down before the
steps (somebody is asleep up there: he built it so that nobody has to whisper it), a train on a bridge over one's head, and, across the room, this street in small, with a green light no larger than a match head in front of this very house.

**Not right,** in this order and no more: one clock of six; the wires of the signal, which come in at the window on two glass insulators, cross the room over one's head, go down a pole to a board of ten brass posts, and stop a hand's breadth short of it, their ends bare, their two posts empty (both signals are green all
the same); and, for whoever zooms in, a line of prints finer than a needle on the layout, out of its woods, over its road, up its walk and in at the open door of the small house. None come out.

**Warm:** the supper she left him under a second plate; the breakfast he is halfway through laying for her at the other end of the same table; two wagons that have come in with a star cookie and a folded note; on his bench the small blue engine that is to bring her present down at four, and is not finished; on the shift plan,
two colours that never meet but tomorrow.

## Plan
| Room | Inner size (x, y) | Module, function | Walls, floor | Doors, and what stays free |
|---|---|---|---|---|
| `hall` | -1.05..1.25, 0.18..3.00; passage -0.05..1.25 to y 6.15 | `enhall.hall` | cream over a dado of dark green boards, as in a station; oak strips | Front door 0.91, open at the left; 1.60 wide opening to the railway; stairs from y 3.0, shut by the arm. Free: 0.95 down the passage |
| `living`, the railway | 1.35..8.42, 0.18..5.20 | `entown` (layout), `enliving.living` (corner by the fire, tree, window) | warm grey-green paper; oak strips, a rug by the fire | From the hall y 0.55..2.15; to the kitchen x 1.60..2.50. Layout x 2.75..5.05, y 2.30..5.20, grown on to the back wall; one goes round three sides of it, 1.4, 2.1 and 0.95 wide |
| `kitchen` | 1.35..8.42, 5.30..8.02, and x from -0.05 at y 6.25 | `enkitchen.kitchen` | grey-green (yellow until round six: with the lamps it made one yellow of everything); vinyl in small squares | From the hall x 0.15..1.05; back door x 1.75..2.65 (hers; open since he has been out at the garden's line). Table under the wagon shelf, x 3.0..4.3, y 5.3..6.15 |
| `bench`, the workshop | -3.72..-1.15, 0.18..6.05 | `enbench.bench` | plaster, grey-green; brown linoleum | From the hall y 2.05..2.85; to the garage y 4.65..5.45 (shut). Bench along the left wall, y 0.9..3.5 |
| `wash` | -3.72..-0.15, 6.15..8.02 | `enwash.wash` | tiles, pale; small tiles | From the kitchen y 6.60..7.36 |

Windows, all in the shell as before: bench x -3.0..-1.9; living x 3.35..6.05; kitchen sink x 5.5..6.9.
**Upstairs is shut:** the arm is down and the lamp is red. It stays so until the ground floor is as good as the grandmother's; `UP` is 2.70 and the flight is a true one, so it can be opened later by raising the arm and taking away one solid.

## The line
S gauge, one to sixty-four, 22.5 mm between the rails; `enline.py` holds its middle as a chain of straights and bends. It is ONE closed run, so that one train can go for ever without backing: a loop round the workshop on hung shelves at 2.24 m, a truss bridge over the hall, over the opening and the window, down the
right wall and over the fire on a rack (twelve in a hundred), round the street at 1.10 m, through the wall to the kitchen table and back through the wall at a slant. The middle part is run both ways. Points with heights: `out/v5/engineer/track.json`, made by `build_engineer.py`, and as `track` in `engineer_in.json`.

## The street in small
From `plan/plan.json` itself: road, thirteen lots, pond, ridge, street lamps, great tree, woods; places at one to seventy, houses at one to sixty-four, as he would have cheated. Turned so that the fronts on the far side look at whoever comes in from the hall, 1516 among them.

## Half done, room by room
- **Hall:** his boots off at the foot of the stairs, one unlaced, one not; the lunch pail open on the bench, the flask out of it, its cup still wet.
- **Railway:** a thirteenth lamp post lies on its side by its hole, tweezers beside it; a box of spare spruces.
- **Kitchen:** supper covered and cold, the fork taken up and laid down; her place: saucer, cup upside down, knife, no spoon yet: the drawer stands open.
- **Workshop:** the iron in its spring, the blue engine without its cab, coffee, the radio low.
- **Wash:** his work shirt in the basin, soaking.

## The garden (tools/backs/by_engineer.py, engineer.json)
A second closed run shares the workshop's loop and the bridge: `garden` in track.json and in engineer_in.json, 85 m. It turns off on the hall bridge, follows the passage's right wall over one's head, crosses the kitchen's end, goes out through the back wall at 2.69 m over the snow, down a cedar trestle in two bends (one walks under it as far as x -2.8), once round a loop he has cleared, and the same way home.
A third track leaves the loop straight on for the wood. Nobody has cleared it: his little plough stands with its lamp on before a drift as high as itself, behind it only the tops of telegraph poles come out of the snow, and at the end of them, a hand long, a platform with a bench, a lamp and a green signal, and in its snow the mark of a case that was set down. The prints finer than a needle that one may have found indoors begin here, and go up the trestle's plank and in at the hole in the wall.
He himself has gone to his crate, to the plough, and straight back in: tools/backs/engineer.json. The lantern on the crook is what one sees from the back step.

## For whoever stays
At once: the bridge with its train over one's head, the red arm, the street in small, two green lights. Looking: whose supper it is, what the wagon brings, the empty plate for four o'clock, the clock that has kept the hour of the branch's last train, the bare wire ends. Late: in the window of his small house there is a table, and on it a road goes round, thirteen lamps, a green one; the prints; the platform. Nothing of it waits for a clock.
**What answers** (tools/engineer/endeeds.py, for_the_parent.md): whoever has been out at the loop and comes in again finds the sixth clock right, the door of the small 1516 shut and its dark window lit, and in the passage a brown case with snow on it. One star is gone from the wagon when one comes back to the kitchen.
The trains (src/world/rail.ts): the train starts when somebody enters the hall, and takes the garden's run when somebody leaves by the back door, so that it comes out of the wall over them; the dwarf signal can blink once when it passes.

## Light
Warm islands: bench (0.30), the lamp over the kitchen table (0.26, within a deep shade: light on the table and the wagon shelf, dusk elsewhere), hood (0.085), the reading lamp by the fire (0.18), a strip lamp over the model board and the fire (0.16), a green-enamelled station lamp in the hall (0.16), over the desk (0.075), a caboose's marker lamp in the wash room (0.085). The street has its own: lamps, windows, tree. The garden: a lantern (0.42), a works lamp under the trestle (0.20), and three no larger than a grain.
