# Vantage

First-person places in the browser: real ones where something is slightly impossible. No interface, nobody else there. Each scene is a project in its own folder (`bridge/`, `christmas/`).

**Read before working on a scene**
1. `docs/HOW-WE-WORK.md`: where detail goes, how rounds and briefs are done, image generation, the checks. Every agent that builds something reads it too.
2. The scene's `docs/HANDOFF.md`: where it stands, what Caden decided, the map of the code, traps already paid for.
3. For Christmas: the newest `docs/ROUNDn.md` (what is under way and who owns what), `docs/STORIES.md` before touching any house.

**Always**
- A steady 60 fps on the T550 comes before everything; then that things make sense; then shape before surface.
- Every scene runs on the T550. To open one for Caden, start `pnpm play` in its folder, never just hand over a localhost link: his everyday browser draws on the Intel chip.
- Public repo: only free assets with their credit, no brands, no real people, nothing private.
- Heavy commands go through `~/.cache/vantage-agents/cpu` and `gpu`, so that agents share the machine.
- Look at what you made, on the page, through the camcorder, before calling it done; say what you have not looked at.
- **When you learn something that will hold next time, or Caden corrects how we work, change `docs/HOW-WE-WORK.md` in the same session** (its part 8 says how). Tell running agents as well.
