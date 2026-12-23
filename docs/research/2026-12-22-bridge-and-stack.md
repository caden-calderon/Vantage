# Bridge scene and stack research (2026-12-22)

Status: a rough test of the bridge is built on this stack (`src/scenes/bridge`). Target: NVIDIA T550 laptop, 4 GB.

## What the rough test showed
- **The shaft holds up in motion.** It is nowhere in the code: it is the air the handrails keep the lamp strips from
  lighting. It leans as you sidestep and becomes a sharp slanted sheet beside the railing, as in the lion video.
- **No 3D light volume is needed here.** The lamps are straight strips, so their light in the air has a closed form
  (`light.ts`). This replaces step 1 of the rendering plan below. Snow is a function of time, so it needs no compute either.
- **Speed on the T550:** about 4 to 6 ms of GPU time a frame at 1680x945, 95th percentile 9 to 15 ms. About 70 fps in
  a 1.6-megapixel window.
- **Two GPUs:** Chrome loses the WebGPU device if it composites on Intel and draws on NVIDIA. `scripts/play.sh` avoids it.
- **Load:** about 4 s of building, nearly all of it the stand-in lions.
- **A cold critique (Neon) scored it 3/10**, before the flakes were reworked. Worst: lions, flakes, flat footprints,
  crude pavilion, plain stone. It also called the shaft and the all-gold colour wrong; the videos show both are right.

## Second pass (2026-12-23): endless bridge, carved stone
Replaces what the rough-test notes above say about lions, pavilion, load time and speed.
- **No ends.** 150 m swells of 63 bays repeat; the walker is moved back 600 m now and then. Everything tied to place repeats over that.
- **Stone is sculpted by code, light is baked.** Every bay is lit alike, so one bake with real bounces serves the whole bridge.
  8 lions (2048 px, 14k triangles near, 1.5k far) and 4 railing bays (10k near, 1k far).
- **Bake traps met:** smooth-shaded big blocks let light through walls (Cycles' shadow terminator offset; now 0 and flat shaded).
  One-cell pinholes in a sculpt eat the light mesh's triangles; blur the field before meshing.
- **T550 bakes** need the official Blender (nixpkgs' has no CUDA or OptiX): one 2048 px, 48-sample light pass takes 30 to 80 s.
- **GPU time at 1680x945, card otherwise idle, three runs:** 10.8 to 12.7 ms at hero, 9.6 at the rail, 10 beside a lion; 95th percentile up to 13.5 ms.

## Proposed stack
- three.js r188 (released 2026-12-21), `WebGPURenderer` + TSL, TypeScript + Vite, no UI framework. Pin the version.
- Require real WebGPU. The WebGL 2 fallback has no 3D storage textures and limited compute.
- Risk: the r188 manual still calls the renderer experimental. PlayCanvas 2.25 is the fallback engine; it has built-in fog with shadowed local lights.
- Starting points (r188 `examples/`): `webgpu_demo_hall`, `webgpu_volume_lighting_traa`, `webgpu_compute_particles_snow`, `webgpu_upscaling_taau`.
- Spark splats need the classic WebGLRenderer. three.js has its own `GaussianSplat` addon for WebGPU.

## The dark shaft
Cause, confirmed by the close-up lion video: light strips run outside both railings, so the air above the deck is in the bridge's own shadow.
Night photos show those strips. `shaft-simulation.mjs` (single scattering, straight bridge, solid parapets) gives a
dark wedge at the vanishing point, widening upward, for all five lamp layouts tried. None matches exactly: most are
wider than the reference. Lamp distance from the wall and beam angle control the shape. The simulation ignores the
bridge's hump, the gaps in the railing and multiple scattering.

![Layouts A to E, in reading order (the first tile was the reference and is left out)](shaft-simulation.png)

## Rendering plan
1. Lamps never move: bake their light and shadow into a 3D volume on load. Fog and snowflakes both read it.
2. March the fog at reduced resolution with temporal accumulation.
3. Compute snow in boxes that wrap around the walker, drawn as motion streaks after temporal AA so it does not ghost.
4. Deck: displaced snow near the walker, live footprints in a texture that follows them.
5. Railings and lions: real meshes with separate snow caps, not a white shader blend.
6. Restrained camera pass: lagging exposure, halation on clipped lamps, grain.

## The real bridge
150 m long, 6.56 m wide on deck (another official page says 8 m), 7 m high, 17 arches, 128 posts, 544 lions,
3000 K lighting. Post spacing about 2.4 m, post height about 1.6 to 1.8 m, deck rise about 5 m: estimates from photos.
East end: Kuoru Pavilion. West end: Nanhu Island.
- https://gygl.beijing.gov.cn/mlgy/mlgy_gyjg01/201912/t20191211_1048145.html
- https://gygl.beijing.gov.cn/whgy/whgy_wsgc/201912/t20191206_885494.html
- https://m.bjnews.com.cn/detail/1727850411129559.html
- https://commons.wikimedia.org/wiki/Category:Seventeen_Arch_Bridge_(details)

## Assets
- Lions: image-to-3D (Hunyuan3D 3.6 and Tripo tested best on carved stone in one small test), 6 to 10 variants,
  cleaned up in Blender. Or the CC BY LiDAR lion:
  https://sketchfab.com/3d-models/lidar-scan-chinese-guardian-lion-cbe9ba2567c14fe79c4eaaec8d8a7660
- Railings: model by hand in Blender.
- Snow, stone, ice materials: Poly Haven and ambientCG (CC0).
- People: unsolved. No free, realistic, rigged winter-clothed characters found.
- Sound (CC0): https://freesound.org/people/MDRivet/sounds/333422/ and https://freesound.org/people/Kinoton/sounds/719961/

## fov-maker (https://github.com/s045pd/fov-maker)
AGPL-3.0: learn from it, do not copy code. WebGL 2, everything made in code, no night snow, box-shaped fog shadows only.
Worth adopting: lamps in real units, one lamp list driving surfaces, fog and particles, six fixed test frames,
close-ups, a blind critic each round, switching layers off to find a fault.
