# Free assets for the Christmas neighborhood (2026-12-24)

Files are in `christmas/out/assets/` (git-ignored, about 0.8 GB); "Local" is relative to it. ★ = use it, ○ = usable with work or as a spare, ✗ = skip.

How things were checked:
- **Licence:** CC0 (or the public domain statement) was read on each asset's own page. The one exception in the lists is marked in Music.
- **Textures** were looked at flat, **models** rendered from their downloaded files (triangles and metres are measured from those renders).
- **Sounds were not listened to.** Verdicts come from spectrograms, loudness and the recordist's notes. Someone must hear them before they ship.
- Poly Haven `arm` = AO, roughness, metalness in R, G, B. Normals are OpenGL (`nor_gl`, `NormalGL`), as three.js wants.

## Textures
All CC0 1.0. Tiling was not tested on a wall.

| What | For | Source | Resolution | Local | Verdict |
| --- | --- | --- | --- | --- | --- |
| red_brick | split-level and ranch brick | <https://polyhaven.com/a/red_brick> | 2K | `textures/red_brick/` | ★ Best house brick: plain red, even courses, grey mortar |
| brick_wall_09 | second house brick | <https://polyhaven.com/a/brick_wall_09> | 2K | `textures/brick_wall_09/` | ★ Soft pink-brown blend, very 70s-90s subdivision; blotches will repeat on a wide wall |
| factory_brick | brown brick, mailbox pillar | <https://polyhaven.com/a/factory_brick> | 2K | `textures/factory_brick/` | ★ Warm brown, crisp |
| red_brick_03 | chimney, fireplace, dark brick house | <https://polyhaven.com/a/red_brick_03> | 2K | `textures/red_brick_03/` | ★ Plum brick, deep mortar; good in raking bulb light |
| Bricks104 | indoor fireplace | <https://ambientcg.com/view?id=Bricks104> | 1K | `textures/Bricks104/` | ○ Clean red with white mortar; a bit synthetic, right for a painted-look hearth |
| red_bricks_04 | old brick | <https://polyhaven.com/a/red_bricks_04> | 1K | `textures/red_bricks_04/` | ✗ Too rough and old for a suburb |
| grey_roof_01 | roof | <https://polyhaven.com/a/grey_roof_01> | 2K | `textures/grey_roof_01/` | ○ Closest to shingles, but they read as wooden shakes. Most roofs are under snow |
| roof_slates_03 | roof at eaves and bare patches | <https://polyhaven.com/a/roof_slates_03> | 2K | `textures/roof_slates_03/` | ○ Slate, but flat and regular: passes as three-tab asphalt shingle from the street. Has a ridge row at the top edge to crop |
| trident_maple_bark | street maples | <https://polyhaven.com/a/trident_maple_bark> | 2K | `textures/trident_maple_bark/` | ★ Real maple, dark, low relief |
| bark_willow_02 | oaks and big old trees | <https://polyhaven.com/a/bark_willow_02> | 2K | `textures/bark_willow_02/` | ★ Willow in name, deep oak-like furrows |
| Bark012 | woods | <https://ambientcg.com/view?id=Bark012> | 2K | `textures/Bark012/` | ○ Fine furrows; yellow-green, needs grading to grey-brown |
| Bark006 | spruce and fir trunks | <https://ambientcg.com/view?id=Bark006> | 2K | `textures/Bark006/` | ★ Grey flaky scales; tone down the orange lichen |
| pine_bark | pines in the woods | <https://polyhaven.com/a/pine_bark> | 2K | `textures/pine_bark/` | ★ Plated and reddish |
| rough_wood | utility poles, fence posts | <https://polyhaven.com/a/rough_wood> | 2K | `textures/rough_wood/` | ★ Split grey timber |
| weathered_planks | fences, sheds | <https://polyhaven.com/a/weathered_planks> | 2K | `textures/weathered_planks/` | ★ |
| white_planks_clean | painted porch, trim, garage panels | <https://polyhaven.com/a/white_planks_clean> | 2K | `textures/white_planks_clean/` | ★ Neutral, tints well |
| WoodSiding009 | clapboard and vinyl siding | <https://ambientcg.com/view?id=WoodSiding009> | 2K | `textures/WoodSiding009/` | ○ Right shape, but yellowed; use its normal map and model the lap, colour it ourselves |
| PaintedWood009C | worn painted wood | <https://ambientcg.com/view?id=PaintedWood009C> | 1K | `textures/PaintedWood009C/` | ○ Heavily worn |
| brushed_concrete | drives, steps, foundations | <https://polyhaven.com/a/brushed_concrete> | 2K | `textures/brushed_concrete/` | ★ |
| Concrete034 | kerbs, sidewalks | <https://ambientcg.com/view?id=Concrete034> | 1K | `textures/Concrete034/` | ○ Very plain |
| asphalt_02 | road where bare | <https://polyhaven.com/a/asphalt_02> | 2K | `textures/asphalt_02/` | ★ With cracks |
| Road012A | road | <https://ambientcg.com/view?id=Road012A> | 1K | `textures/Road012A/` | ○ Cleaner, darker |
| asphalt_snow | edge between road and snow | <https://polyhaven.com/a/asphalt_snow> | 2K | `textures/asphalt_snow/` | ○ Salted, frosty asphalt |
| Snow010A | snow, near | <https://ambientcg.com/view?id=Snow010A> | 2K | `textures/Snow010A/` | ★ Clean and wind-worked |
| Snow006 | snow, normal detail | <https://ambientcg.com/view?id=Snow006> | 2K | `textures/Snow006/` | ★ Subtle |
| snow_02 | trodden snow | <https://polyhaven.com/a/snow_02> | 2K | `textures/snow_02/` | ○ Has scuffs that repeat |
| snow_05 | tyre tracks | <https://polyhaven.com/a/snow_05> | 1K | `textures/snow_05/` | ○ Reference for ruts; mud shows through, tracks are better modelled |
| Ice003 | pond | <https://ambientcg.com/view?id=Ice003> | 1K | `textures/Ice003/` | ○ Cracks are good; too green and clear, needs dusting with snow |
| winter_leaves | forest floor where bare | <https://polyhaven.com/a/winter_leaves> | 1K | `textures/winter_leaves/` | ○ |
| LeafSet019 | conifer branch cards | <https://ambientcg.com/view?id=LeafSet019> | 2K | `textures/LeafSet019/` | ★ Three needle sprays with opacity, closest thing to a spruce atlas | (until round four; since then `tools/trees/sprig/draw.py` draws our own)
| Foliage002 | reeds and dead grass at the pond | <https://ambientcg.com/view?id=Foliage002> | 2K | `textures/Foliage002/` | ★ Four dry seed heads with opacity |
| Foliage003 | dead weeds | <https://ambientcg.com/view?id=Foliage003> | 1K | `textures/Foliage003/` | ○ |
| Foliage005 | dry blades | <https://ambientcg.com/view?id=Foliage005> | 1K | `textures/Foliage005/` | ○ Three blades only |
| LeafSet012 | last oak leaves on twigs | <https://ambientcg.com/view?id=LeafSet012> | 1K | `textures/LeafSet012/` | ★ Dry brown oak leaves with opacity |
| Carpet016 | beige living-room carpet | <https://ambientcg.com/view?id=Carpet016> | 2K | `textures/Carpet016/` | ★ Beige loop pile |
| Carpet011 | cut-pile carpet | <https://ambientcg.com/view?id=Carpet011> | 1K | `textures/Carpet011/` | ○ Right pile, wrong yellow: desaturate to beige |
| Fabric053 | plaid upholstery, blanket | <https://ambientcg.com/view?id=Fabric053> | 1K | `textures/Fabric053/` | ★ Rust and green plaid, exactly the den sofa |
| Fabric051 | dark tartan cushion | <https://ambientcg.com/view?id=Fabric051> | 1K | `textures/Fabric051/` | ★ Matches concept 4's cushion |
| Fabric054 | red tartan: tree skirt, scarf, wrapping paper | <https://ambientcg.com/view?id=Fabric054> | 1K | `textures/Fabric054/` | ★ |
| fabric_pattern_05 | curtains, tablecloth | <https://polyhaven.com/a/fabric_pattern_05> | 1K | `textures/fabric_pattern_05/` | ★ Cream windowpane check, three colours |
| fabric_pattern_07 | kitchen gingham | <https://polyhaven.com/a/fabric_pattern_07> | 1K | `textures/fabric_pattern_07/` | ★ Red, blue and green |
| Fabric018 | knitted wool: stockings, scarf, afghan | <https://ambientcg.com/view?id=Fabric018> | 1K | `textures/Fabric018/` | ★ Big clear stitches; recolour |
| Fabric068 | crochet afghan | <https://ambientcg.com/view?id=Fabric068> | 1K | `textures/Fabric068/` | ○ |
| Fabric085 | knit | <https://ambientcg.com/view?id=Fabric085> | 1K | `textures/Fabric085/` | ○ |
| knitted_fleece | jersey, soft toys | <https://polyhaven.com/a/knitted_fleece> | 1K | `textures/knitted_fleece/` | ○ Looks plain at any distance |
| floral_jacquard | sofa, drapes | <https://polyhaven.com/a/floral_jacquard> | 2K | `textures/floral_jacquard/` | ★ Woven floral relief, dark: recolour it |
| quatrefoil_jacquard_fabric | red drapes, stockings, wrapping | <https://polyhaven.com/a/quatrefoil_jacquard_fabric> | 1K | `textures/quatrefoil_jacquard_fabric/` | ★ |
| velour_velvet | Santa red, bows, armchair | <https://polyhaven.com/a/velour_velvet> | 1K | `textures/velour_velvet/` | ★ |
| wool_boucle | throw, coat | <https://polyhaven.com/a/wool_boucle> | 1K | `textures/wool_boucle/` | ○ Houndstooth check |
| Wallpaper001A | wall and ceiling texture | <https://ambientcg.com/view?id=Wallpaper001A> | 1K | `textures/Wallpaper001A/` | ★ Plain relief; put a museum pattern over it |
| PaintedPlaster017 | painted plasterboard | <https://ambientcg.com/view?id=PaintedPlaster017> | 1K | `textures/PaintedPlaster017/` | ★ |
| oak_veneer_01 | TV cabinet, kitchen doors | <https://polyhaven.com/a/oak_veneer_01> | 2K | `textures/oak_veneer_01/` | ★ Honey oak, the 90s itself |
| Wood052 | orange oak | <https://ambientcg.com/view?id=Wood052> | 1K | `textures/Wood052/` | ○ Strong grain, too orange as it is |
| Wood026 | dark table, mantel | <https://ambientcg.com/view?id=Wood026> | 1K | `textures/Wood026/` | ★ |
| Wood066 | dark walnut, picture frames | <https://ambientcg.com/view?id=Wood066> | 1K | `textures/Wood066/` | ○ |
| Paper003 | wrapping paper creases | <https://ambientcg.com/view?id=Paper003> | 1K | `textures/Paper003/` | ★ Normal map under any printed pattern |
| Paper006 | brown paper, tags | <https://ambientcg.com/view?id=Paper006> | 1K | `textures/Paper006/` | ○ |
| fir_tree_01 maps | conifer branch cards, spruce trunk | <https://polyhaven.com/a/fir_tree_01> | 2K | `textures/fir_twig/` | ★ Six fir sprigs, separate `twig_alpha`, plus branch and trunk bark. The tree itself is 7.9 million triangles, so only its maps were taken |

### Printed patterns (museum photographs)
Art Institute of Chicago; each page says "CC0 Public Domain Designation". They are photographs of real cloth, so crop one repeat and make it tile.

| What | For | Source | Pixels | Local | Verdict |
| --- | --- | --- | --- | --- | --- |
| corncockle | floral sofa | <https://www.artic.edu/artworks/39157> | 1686x1444 | `textures/museum_fabrics/corncockle.jpg` | ★ Beige ground, dusty red and blue flowers: concept 4's sofa |
| windrush | sofa or drapes in another house | <https://www.artic.edu/artworks/39146> | 1686x1198 | `textures/museum_fabrics/windrush.jpg` | ★ Olive and cream |
| kennet | bedroom drapes, wallpaper | <https://www.artic.edu/artworks/37104> | 1686x2105 | `textures/museum_fabrics/kennet.jpg` | ★ Salmon, very 80s |
| cray | wallpaper, armchair | <https://www.artic.edu/artworks/47661> | 843x2112 | `textures/museum_fabrics/cray.jpg` | ★ Pink roses, narrow strip |
| snakeshead | cushion, rug | <https://www.artic.edu/artworks/39170> | 1686x1220 | `textures/museum_fabrics/snakeshead.jpg` | ○ Rich, rather Victorian |
| wey | wrapping paper, dining wallpaper | <https://www.artic.edu/artworks/74713> | 843x1373 | `textures/museum_fabrics/wey.jpg` | ★ Red with gold vines, reads as gift wrap |
| quilt_top | quilt on a sofa back or bed | <https://www.artic.edu/artworks/66035> | 1686x1674 | `textures/museum_fabrics/quilt_top.jpg` | ★ Red and green on white, looks like Christmas |

## Models
### Poly Haven (CC0 1.0, glTF with 1K maps)
Page: `https://polyhaven.com/a/ID`. Sizes are width x depth x height in metres; where a file holds several pieces, that is the whole row.
Reduce anything over about 10k triangles. Most were built as hero objects, and here they are seen through a window.

| ID | For | Triangles | Size | Verdict |
| --- | --- | --- | --- | --- |
| [television_02](https://polyhaven.com/a/television_02) | CRT in every living room | 2,310 | 0.4 x 0.35 x 0.41 | ★ Right shape. Small (13 inch or so): scale up. "PARAGON Viewing System" is printed on it; paint that out |
| [sofa_03](https://polyhaven.com/a/sofa_03) | living room | 8,003 | 2.73 x 0.93 x 1.12 | ★ Three-seat, rolled arms, paisley cushions, very 90s |
| [Sofa_01](https://polyhaven.com/a/Sofa_01) | sofa | 4,101 | 1.57 x 0.66 x 0.8 | ○ Carved French frame; not suburban unless recovered |
| [ArmChair_01](https://polyhaven.com/a/ArmChair_01) | armchair | 5,626 | 0.85 x 0.77 x 1.07 | ○ Same formal style |
| [mid_century_lounge_chair](https://polyhaven.com/a/mid_century_lounge_chair) | dad's chair | 6,148 | 1.01 x 1.19 x 1.17 | ★ |
| [Rockingchair_01](https://polyhaven.com/a/Rockingchair_01) | by the tree, porch | 11,866 | 0.71 x 0.83 x 0.99 | ★ |
| [Ottoman_01](https://polyhaven.com/a/Ottoman_01) | footstool | 4,240 | 0.88 x 0.62 x 0.62 | ★ |
| [vintage_day_bed](https://polyhaven.com/a/vintage_day_bed) | sun room | 2,715 | 1.97 x 0.85 x 1.13 | ○ Floral quilt is good; messy |
| [throw_pillows_01](https://polyhaven.com/a/throw_pillows_01) | cushions | 6,362 | 1.02 x 0.63 x 0.45 | ★ Zigzag 70s knit |
| [small_wooden_table_01](https://polyhaven.com/a/small_wooden_table_01) | coffee table | 3,410 | 0.92 x 0.44 x 0.53 | ★ Lower the legs a little |
| [side_table_01](https://polyhaven.com/a/side_table_01) | lamp table, TV stand | 2,756 | 0.55 x 0.45 x 0.55 | ★ Light oak |
| [side_table_tall_01](https://polyhaven.com/a/side_table_tall_01) | plant or phone stand | 6,408 | 0.38 x 0.38 x 0.76 | ★ |
| [WoodenTable_01](https://polyhaven.com/a/WoodenTable_01) | long low table or bench | 952 | 1.8 x 0.66 x 0.55 | ○ Rustic |
| [round_wooden_table_01](https://polyhaven.com/a/round_wooden_table_01) | dining table | 8,640 | 1.4 x 1.4 x 1.01 | ★ |
| [painted_wooden_chair_01](https://polyhaven.com/a/painted_wooden_chair_01) | kitchen chairs | 724 | 0.43 x 0.54 x 0.96 | ★ 724 triangles |
| [dining_chair_02](https://polyhaven.com/a/dining_chair_02) | dining chairs | 22,013 | 0.43 x 0.58 x 0.97 | ○ Tufted leather, slightly late |
| [wooden_stool_01](https://polyhaven.com/a/wooden_stool_01) | stool | 10,946 | 0.43 x 0.44 x 0.44 | ○ Worn |
| [vintage_cabinet_01](https://polyhaven.com/a/vintage_cabinet_01) | china cabinet | 61,096 | 2.02 x 0.67 x 2.24 | ★ Exactly the dining room hutch; heavy |
| [vintage_wooden_drawer_01](https://polyhaven.com/a/vintage_wooden_drawer_01) | sideboard | 5,184 | 1.72 x 1.01 x 1.09 | ★ Oak |
| [wooden_bookshelf_worn](https://polyhaven.com/a/wooden_bookshelf_worn) | bookcase | 10,106 | 1.37 x 0.58 x 2.06 | ○ Too weathered: swap its wood for oak_veneer_01 |
| [book_encyclopedia_set_01](https://polyhaven.com/a/book_encyclopedia_set_01) | shelf | 67,306 | 0.55 x 0.16 x 0.24 | ★ The encyclopedia set! Heavy, bake or cut down |
| [fancy_picture_frame_01](https://polyhaven.com/a/fancy_picture_frame_01) | over the sofa | 938 | 0.6 x 0.02 x 0.46 | ★ Gilt landscape, 938 triangles |
| [fancy_picture_frame_02](https://polyhaven.com/a/fancy_picture_frame_02) | over the mantel | 35,102 | 0.66 x 0.09 x 0.77 | ○ 35k triangles |
| [hanging_picture_frame_02](https://polyhaven.com/a/hanging_picture_frame_02) | wall | 3,678 | 0.75 x 0.03 x 0.5 | ○ My render shows its glass black; needs a glass material |
| [hanging_picture_frame_03](https://polyhaven.com/a/hanging_picture_frame_03) | hallway | 24,348 | 0.39 x 0.03 x 0.5 | ○ |
| [standing_picture_frame_01](https://polyhaven.com/a/standing_picture_frame_01) | mantel, TV top | 1,634 | 0.1 x 0.2 x 0.25 | ★ |
| [standing_picture_frame_02](https://polyhaven.com/a/standing_picture_frame_02) | mantel, TV top | 2,986 | 0.1 x 0.22 x 0.27 | ★ |
| [mantel_clock_01](https://polyhaven.com/a/mantel_clock_01) | mantel | 25,721 | 0.34 x 0.13 x 0.16 | ★ |
| [vintage_grandfather_clock_01](https://polyhaven.com/a/vintage_grandfather_clock_01) | hall | 8,582 | 0.63 x 0.43 x 2.19 | ★ |
| [ornate_mirror_01](https://polyhaven.com/a/ornate_mirror_01) | hall | 14,246 | 0.49 x 0.03 x 0.74 | ○ |
| [Chandelier_01](https://polyhaven.com/a/Chandelier_01) | dining room | 26,860 | 0.75 x 0.82 x 0.8 | ★ Brass with little shades. Its shade is also the nearest to a table lamp |
| [brass_candleholders](https://polyhaven.com/a/brass_candleholders) | mantel | 41,936 | 1.05 x 0.36 x 0.84 | ★ Heavy |
| [potted_plant_02](https://polyhaven.com/a/potted_plant_02) | TV cabinet, corner | 69,806 | 0.7 x 0.66 x 0.84 | ★ Reads as a pothos or arrowhead vine |
| [potted_plant_01](https://polyhaven.com/a/potted_plant_01) | corner | 176,226 | 0.59 x 0.63 x 1.35 | ○ 176k triangles |
| [potted_plant_04](https://polyhaven.com/a/potted_plant_04) | sill | 8,929 | 0.17 x 0.18 x 0.27 | ★ |
| [tea_set_01](https://polyhaven.com/a/tea_set_01) | table | 40,296 | 0.92 x 0.48 x 0.16 | ★ |
| [boombox](https://polyhaven.com/a/boombox) | kitchen, bedroom | 10,168 | 0.72 x 0.19 x 0.47 | ★ |
| [gamepad](https://polyhaven.com/a/gamepad) | carpet before the TV | 9,546 | 0.4 x 0.43 x 0.02 | ○ Looks like a well-known console's pad; recolour the buttons or leave out |
| [wicker_basket_01](https://polyhaven.com/a/wicker_basket_01) | hearth, wool | 22,276 | 0.38 x 0.3 x 0.12 | ★ |
| [chess_set](https://polyhaven.com/a/chess_set) | coffee table | 76,920 | 0.55 x 0.55 x 0.11 | ○ Heavy |
| [lightbulb_01](https://polyhaven.com/a/lightbulb_01) | reference for glass and filament | 4,372 | 0.06 x 0.06 x 0.1 | ○ Household bulb, not C7 or C9 |
| [fire_hydrant](https://polyhaven.com/a/fire_hydrant) | street | 86,316 | 0.87 x 0.32 x 0.8 | ★ Reduce from 43k each |
| [metal_trash_can](https://polyhaven.com/a/metal_trash_can) | side of the house | 13,960 | 1.85 x 0.56 x 0.91 | ★ Two, one rusty |
| [trashbag](https://polyhaven.com/a/trashbag) | kerb | 4,482 | 0.53 x 0.46 x 0.57 | ★ |
| [modular_street_seating](https://polyhaven.com/a/modular_street_seating) | park bench | 25,156 | 4.34 x 0.77 x 0.95 | ★ Slatted bench with iron ends; the kit has other parts |
| [wooden_picnic_table](https://polyhaven.com/a/wooden_picnic_table) | back yards, park | 10,210 | 2.24 x 3.02 x 0.75 | ★ |
| [covered_car](https://polyhaven.com/a/covered_car) | one drive | 12,592 | 1.79 x 4.38 x 1.41 | ★ Unbranded car under a tarpaulin, 12.6k. The only realistic car found; good under snow |
| [modular_electricity_poles](https://polyhaven.com/a/modular_electricity_poles) | poles and wires | 200,610 | 13.12 x 1.96 x 7.0 | ★ Kit: poles, crossarms, insulators, transformer. Use a few parts |
| [security_light](https://polyhaven.com/a/security_light) | lamp on a pole or garage | 4,668 | 0.32 x 0.42 x 0.53 | ★ American barn light, ideal for the sodium lamp head |
| [modular_metal_gutter](https://polyhaven.com/a/modular_metal_gutter) | eaves | 16,490 | 2.27 x 1.51 x 1.84 | ○ Kit; round zinc, more European |
| [utility_box_02](https://polyhaven.com/a/utility_box_02) | verge | 6,268 | 0.92 x 0.43 x 1.12 | ○ European green cabinet |
| [water_manhole_cover](https://polyhaven.com/a/water_manhole_cover) | road | 6,301 | 0.69 x 0.69 x 0.07 | ★ |
| [garden_hose_wall_mounted_01](https://polyhaven.com/a/garden_hose_wall_mounted_01) | side wall | 11,684 | 0.47 x 0.25 x 0.56 | ★ |
| [garden_gnome](https://polyhaven.com/a/garden_gnome) | front yard | 28,858 | 0.26 x 0.21 x 0.6 | ★ In a snow cap |
| [plastic_monobloc_chair_01](https://polyhaven.com/a/plastic_monobloc_chair_01) | patio | 3,356 | 0.64 x 0.63 x 0.88 | ★ Pure 90s |
| [wooden_broom](https://polyhaven.com/a/wooden_broom) | porch, snowman | 14,258 | 0.49 x 0.11 x 1.45 | ★ |
| [rubber_boots](https://polyhaven.com/a/rubber_boots) | porch | 56,128 | 0.89 x 0.27 x 0.37 | ★ Check for a label at close range |
| [wooden_ladder](https://polyhaven.com/a/wooden_ladder) | against the eaves, lights half hung | 8,492 | 0.96 x 0.5 x 1.33 | ★ Tells a story |
| [modular_chainlink_fence](https://polyhaven.com/a/modular_chainlink_fence) | back yards | 89,232 | 8.12 x 2.15 x 2.52 | ★ Mesh rendered solid in my test: alpha needs wiring |
| [planter_box_01](https://polyhaven.com/a/planter_box_01) | porch | 8,094 | 0.91 x 0.41 x 0.42 | ★ |
| [fir_sapling](https://polyhaven.com/a/fir_sapling) | young firs | 433,021 | 2.74 x 0.83 x 1.3 | ○ Three saplings, needles as geometry, 433k triangles; sparse. Reference or a baked impostor only |
| [shrub_02](https://polyhaven.com/a/shrub_02) | bare bushes at the house | 27,254 | 6.57 x 2.54 x 2.55 | ★ Four bare twiggy shrubs; closest to winter shrubs |
| [shrub_04](https://polyhaven.com/a/shrub_04) | shrub | 27,327 | 0.58 x 0.15 x 0.22 | ○ In leaf |
| [dry_branches_medium_01](https://polyhaven.com/a/dry_branches_medium_01) | snowman arms, fallen branches | 16,803 | 1.06 x 1.3 x 0.34 | ★ |
| [dead_tree_trunk_02](https://polyhaven.com/a/dead_tree_trunk_02) | woods | 83,128 | 4.05 x 1.06 x 1.06 | ★ Reduce |
| [tree_stump_01](https://polyhaven.com/a/tree_stump_01) | woods | 41,046 | 1.43 x 1.59 x 0.57 | ★ |
| [bark_debris_01](https://polyhaven.com/a/bark_debris_01) | forest floor | 193,406 | 1.21 x 0.67 x 0.11 | ✗ 193k triangles, will be under snow |

Local path is `models/ID/ID_1k.gltf`.

### OpenGameArt (each page says CC0)
All low detail. Good for proportions or far away, not for a close look.

| What | For | Source | Triangles | Local | Verdict |
| --- | --- | --- | --- | --- | --- |
| PSX Style Cars, by GGBot | cars 1 (wagon), 2 (90s sedan), 4 (90s minivan), 5 (80s sedan) | <https://opengameart.org/content/psx-style-cars> | 312-476 | `models/oga_cars/` | ○ Right eras and shapes, pixel-art maps. Only as a base to model over, or far off under snow. Grilles resemble real makes and car 4's mark looks like a real badge: paint over it. Skip car 5's police and taxi maps |
| Low Poly Textured Mailbox | mailbox | <https://opengameart.org/content/low-poly-textured-mailbox> | 176 | `models/oga_mailbox/` | ○ Correct American curb mailbox; map is tiny. Its texture did not load in my render, relink it. Quicker to remodel |
| Toboggan | sled | <https://opengameart.org/content/toboggan> | 746 | `models/oga_toboggan/` | ★ Slatted wooden sled, right shape, needs a wood material and snow |
| Swing | playground swings | <https://opengameart.org/content/swing> | 1,376 | `models/oga_swing/` | ○ Plain A-frame, one seat; use for proportions |

Looked at and left out: snowman (three smooth balls), antique lamp (Victorian double oil lamp), family house collection (European houses), 86 household items,
vegetation pack, Kenney kits (toy style). The Poly Pizza listings searched turned up only low-poly work. The Smithsonian open 3D search showed nothing for a 90s living room.

### Nothing good exists: model these ourselves
- **The lights:** C7 and C9 bulbs, sockets, cords, mini-lights.
- **Trees:** bare maples and oaks, and snow-laden spruces. No usable CC0 bare tree was found. Build them from the bark and sprig maps above.
- **Cars:** a 90s minivan, wagon and sedan without a brand. Under thick snow this is mostly a silhouette.
- **Yard:** snowmen, blow-mould Santa, candle and snowman figures, curb mailbox, swing set, basketball hoop, plastic wheelie bin, sodium street lamp with a cobra head (use `security_light` for the simpler kind).
- **Indoors:** pleated-shade brass table lamp, oak entertainment centre, curtains, floral sofa (block shape with the `corncockle` cloth), fireplace with tools, stockings, presents, the Christmas tree and its ornaments. Poly Haven has no fireplace tools and no drawn curtains.
- **Wrapping paper:** none found as such; make it from the tartans, `wey` and simple drawn patterns over `Paper003`.
- **True asphalt shingles** and **vinyl siding:** none found; both are easy as geometry or a shader.

## Sounds
Freesound public previews (about 192 kbit/s Ogg, no login), CC0 1.0 read on each page. Files over 200 s hold only the first 150 s or so. **Not heard yet**, see the top.

| Slot | Source | By | Length on page | Local | Verdict from spectrogram and notes |
| --- | --- | --- | --- | --- | --- |
| lamp hum | <https://freesound.org/people/ideaph/sounds/641208/> | ideaph | 54 s | `sounds/lamp_hum_641208.ogg` | ★ Pole-side transformer at night: steady, strong harmonics, loops easily. Best sodium lamp hum |
| lamp hum | <https://freesound.org/people/ChristmasKrumble666/sounds/760789/> | ChristmasKrumble666 | 1094 s | `sounds/lamp_hum_760789.ogg` | ★ A broken streetlight itself, steady. Use only this first part: the recordist put a song at the end of the original |
| lamp hum | <https://freesound.org/people/Nox_Sound/sounds/553075/> | Nox_Sound | 20 s | `sounds/lamp_hum_553075.ogg` | ○ Short light buzz loop, quiet |
| lamp hum | <https://freesound.org/people/Fedor_Ogon/sounds/649260/> | Fedor_Ogon | 54 s | `sounds/lamp_hum_649260.ogg` | ○ Quiet transformer |
| fluoro | <https://freesound.org/people/kyles/sounds/637546/> | kyles | 94 s | `sounds/fluoro_637546.ogg` | ★ Fluorescent tube starting and buzzing, dry: garage or kitchen, and lights returning |
| furnace | <https://freesound.org/people/kyles/sounds/451924/> | kyles | 69 s | `sounds/furnace_451924.ogg` | ★ Church basement, deep and steady: furnace |
| furnace | <https://freesound.org/people/Anthousai/sounds/398818/> | Anthousai | 31 s | `sounds/furnace_398818.ogg` | ★ Heater, very steady, short loop |
| vent | <https://freesound.org/people/kiefspoon/sounds/339322/> | kiefspoon | 157 s | `sounds/vent_339322.ogg` | ○ Vent, quiet |
| fridge | <https://freesound.org/people/adamdavidsmith/sounds/877268/> | adamdavidsmith | 61 s | `sounds/fridge_877268.ogg` | ★ Refrigerator, even |
| train | <https://freesound.org/people/flumpytripod/sounds/841541/> | flumpytripod | 23 s | `sounds/train_841541.ogg` | ★ Train far away in southern Ohio: the right country and distance; quiet, raise it |
| train | <https://freesound.org/people/TRP/sounds/574427/> | TRP | 26 s | `sounds/train_574427.ogg` | ○ Very distant horn with birds and noise: filter it |
| train | <https://freesound.org/people/kyles/sounds/451212/> | kyles | 396 s | `sounds/train_451212.ogg` | ★ Night haze over a distant highway, a freight train with horn about 60-75 s in |
| highway | <https://freesound.org/people/visionear/sounds/573322/> | visionear | 136 s | `sounds/highway_573322.ogg` | ★ Highway far off, even, loops well |
| highway | <https://freesound.org/people/kyles/sounds/637365/> | kyles | 270 s | `sounds/highway_637365.ogg` | ○ Closer, passing cars |
| dog | <https://freesound.org/people/flumpytripod/sounds/885679/> | flumpytripod | 22 s | `sounds/dog_885679.ogg` | ★ One dog far off on a still night, almost silent around it; raise it |
| dog | <https://freesound.org/people/nmscher/sounds/85574/> | nmscher | 34 s | `sounds/dog_85574.ogg` | ○ Distant dog, but autumn crickets |
| dog | <https://freesound.org/people/felix.blume/sounds/705299/> | felix.blume | 171 s | `sounds/dog_705299.ogg` | ✗ Village dogs, many and loud |
| wind trees | <https://freesound.org/people/kyles/sounds/454373/> | kyles | 506 s | `sounds/wind_trees_454373.ogg` | ★ Winter wind through big leafless maples in a suburb, exactly our place |
| wind trees | <https://freesound.org/people/kyles/sounds/637566/> | kyles | 55 s | `sounds/wind_trees_637566.ogg` | ★ Light wind in bare winter trees; very quiet, raise it |
| chimes | <https://freesound.org/people/giddster/sounds/437337/> | giddster | 89 s | `sounds/chimes_437337.ogg` | ★ Chimes recorded indoors, no wind noise: cut single notes |
| chimes | <https://freesound.org/people/Profispiesser/sounds/521027/> | Profispiesser | 71 s | `sounds/chimes_521027.ogg` | ★ Close chimes with gaps, mono |
| screen door | <https://freesound.org/people/lukiacostello/sounds/446255/> | lukiacostello | 55 s | `sounds/screen_door_446255.ogg` | ★ Old wooden screen door spring |
| screen door | <https://freesound.org/people/itinerantmonk108/sounds/737549/> | itinerantmonk108 | 10 s | `sounds/screen_door_737549.ogg` | ★ Screen door opens and closes; peaks clip slightly |
| ice | <https://freesound.org/people/Vrymaa/sounds/737896/> | Vrymaa | 58 s | `sounds/ice_737896.ogg` | ★ Lake ice booming and cracking, close, no background: cut single cracks. Very loud, use sparingly |
| ice | <https://freesound.org/people/aerror/sounds/847807/> | aerror | 454 s | `sounds/ice_847807.ogg` | ★ Lake ice rumbling, long and spaced |
| ice | <https://freesound.org/people/toban/sounds/613571/> | toban | 158 s | `sounds/ice_613571.ogg` | ○ Good ice, but birds and a dog |
| swing | <https://freesound.org/people/bajko/sounds/387896/> | bajko | 17 s | `sounds/swing_387896.ogg` | ★ Metal swing squeak, clean: best for one swing moving alone |
| swing | <https://freesound.org/people/voho/sounds/320479/> | voho | 23 s | `sounds/swing_320479.ogg` | ○ Squeaks a lot, noisier |
| swing | <https://freesound.org/people/felix.blume/sounds/410517/> | felix.blume | 121 s | `sounds/swing_410517.ogg` | ✗ Busy playground, noisy |
| sleigh | <https://freesound.org/people/se2001/sounds/478601/> | se2001 | 42 s | `sounds/sleigh_478601.ogg` | ★ Sleigh bells shaken rhythmically, clean: Santa, far and filtered |
| sleigh | <https://freesound.org/people/beerbelly38/sounds/550317/> | beerbelly38 | 62 s | `sounds/sleigh_550317.ogg` | ★ Hand sleigh bells, long, fades in and out |
| powerdown | <https://freesound.org/people/Qvantor/sounds/886834/> | Qvantor | 2 s | `sounds/powerdown_886834.ogg` | ★ Big switch thrown, mains hum dying and sagging in pitch: the power cut in one file |
| powerdown | <https://freesound.org/people/jessepash/sounds/139970/> | jessepash | 9 s | `sounds/powerdown_139970.ogg` | ★ Real industrial breaker, with transformer buzz behind |
| powerdown | <https://freesound.org/people/EchoCinematics/sounds/131599/> | EchoCinematics | 2 s | `sounds/powerdown_131599.ogg` | ○ Synthetic breaker clunk |
| tv static | <https://freesound.org/people/synth2/sounds/721495/> | synth2 | 7 s | `sounds/tv_static_721495.ogg` | ★ TV static |
| tv off | <https://freesound.org/people/Qvantor/sounds/881762/> | Qvantor | 1 s | `sounds/tv_off_881762.ogg` | ★ CRT switching off, short whine and pop |
| flagpole | <https://freesound.org/people/felix.blume/sounds/640689/> | felix.blume | 140 s | `sounds/flagpole_640689.ogg` | ★ Cord tapping a flagpole, gentle wind (some insects: cut around them) |
| flagpole | <https://freesound.org/people/datbot/sounds/795859/> | datbot | 61 s | `sounds/flagpole_795859.ogg` | ★ Halyard ringing on metal, louder |
| flagpole | <https://freesound.org/people/felix.blume/sounds/640688/> | felix.blume | 601 s | `sounds/flagpole_640688.ogg` | ○ Pole humming; the preview holds only 56 s |
| fire | <https://freesound.org/people/Davor/sounds/382616/> | Davor | 80 s | `sounds/fire_382616.ogg` | ★ Fire in a fireplace |
| clock | <https://freesound.org/people/giddster/sounds/434841/> | giddster | 64 s | `sounds/clock_434841.ogg` | ★ Kitchen wall clock |

Rejected although marked CC0, because the uploader may not own them: Freesound 591873 (train horn, "taken from a YouTube compilation"), 886280 (muffled TV, made from a
1972 horror film; its public domain claim is unchecked) and 725610 ("re-mastered" snowy town, origin unstated).

**Make or find:** snow sliding off a branch or roof (no recording found: layer the bridge's `deep` and `scuff` snow with a soft thump), TV murmur (nobody's programme is safe:
filter our own carols and noise until no word is clear), wind in pines specifically (use the bare-tree wind, or filtered noise).

## Music
Every tune below is old enough to be free: the composers named had all died by 1900 and the rest are traditional. **Recordings:** under the US Music Modernization Act
(17 U.S.C. § 1401) those published before 1923 became free on 2022-01-01, and each later year follows after 100 years. By UCSB's
[Public Domain Day 2026](https://adp.library.ucsb.edu/index.php/resources/detail/516), everything up to the end of 1925 is free now. All picks are dated 1906-1922, clear of the edge.
That is US law; other countries differ. The dates are as catalogued, and for the Library of Congress ones they are recording dates.
Library of Congress National Jukebox copies carry the Public Domain Mark and a rights statement on their archive.org page. The others (George Blood 78s, UCSB Edison)
carry **no licence statement**: they rest on age alone. So prefer the National Jukebox ones.
All are full-length MP3s in `sounds/carols/`, named by archive.org identifier. Not heard yet.

| Carol | Artist | Date | Label or collection | Source | Verdict |
| --- | --- | --- | --- | --- | --- |
| Silent Night (Gruber) | Felix Arndt, instrumental | 1914-12-31 | Library of Congress National Jukebox; Public Domain Mark on page | [loc-jukebox-11978-silent-night-holy-night](https://archive.org/details/loc-jukebox-11978-silent-night-holy-night) | ★ First choice: no words, 1:57, clean signal over surface noise |
| Stille Nacht (Gruber) | Lufsky, Stehl, Prince; instrumental | 1908-11-30 | Library of Congress National Jukebox; Public Domain Mark on page | [loc-jukebox-761368-stille-nacht-heilige-nach](https://archive.org/details/loc-jukebox-761368-stille-nacht-heilige-nacht) | ★ Quiet, noisy: through a wall |
| Silent Night | Metropolitan Trio, sung | 1909-11-30 | Library of Congress National Jukebox; Public Domain Mark on page | [loc-jukebox-761693-silent-night](https://archive.org/details/loc-jukebox-761693-silent-night) | ★ |
| Stille Nacht | Emil Muench, sung in German | 1906-02-08 | Library of Congress National Jukebox; Public Domain Mark on page | [loc-jukebox-122507-stille-nacht-heilige-nach](https://archive.org/details/loc-jukebox-122507-stille-nacht-heilige-nacht) | ○ 1906, very old sound |
| Silent Night | Taylor Trio: violin, cello, piano | 1922-10 | Gennett; by age only | [78_silent-night-holy-night-stille-nacht-heil](https://archive.org/details/78_silent-night-holy-night-stille-nacht-heilge-nacht_taylor-trio-gruber_gbia0421620a) | ★ A parlour trio |
| Silent Night | Hackel-Berge Trio | 1920 | Puritan; by age only | [78_silent-night-holy-night_hackel-berge-trio](https://archive.org/details/78_silent-night-holy-night_hackel-berge-trio-gruber_gbia0059395b) | ○ Heavy surface noise |
| O Holy Night (Adam) | Rattay, Lennartz, Bourdon and others; instrumental | 1915-04-22 | Library of Congress National Jukebox; Public Domain Mark on page | [loc-jukebox-134013-no-l](https://archive.org/details/loc-jukebox-134013-no-l) | ★ No words |
| O Holy Night | Reinald Werrenrath, Lyric Quartet, sung | 1917-10-03 | Library of Congress National Jukebox; Public Domain Mark on page | [loc-jukebox-26056-o-holy-night](https://archive.org/details/loc-jukebox-26056-o-holy-night) | ★ Fullest sound of the three |
| O Holy Night | Church of the Ascension Choir with Thomas Chalmers | 1909-11-30 | Library of Congress National Jukebox; Public Domain Mark on page | [loc-jukebox-761426-o-holy-night](https://archive.org/details/loc-jukebox-761426-o-holy-night) | ★ Very quiet, ghostly level: raise it |
| It Came Upon the Midnight Clear | Victor Orchestra, Walter B. Rogers | 1915-10-20 | Library of Congress National Jukebox; Public Domain Mark on page | [loc-jukebox-15242-it-came-upon-the-midnight-](https://archive.org/details/loc-jukebox-15242-it-came-upon-the-midnight-clear) | ★ Instrumental with pauses between verses |
| It Came Upon the Midnight Clear | Victor Oratorio Chorus | 1914-10-07 | Library of Congress National Jukebox; Public Domain Mark on page | [loc-jukebox-190754-it-came-upon-the-midnight](https://archive.org/details/loc-jukebox-190754-it-came-upon-the-midnight-clear) | ★ |
| It Came Upon the Midnight Clear (Willis) | Aeolian Mixed Quartet | 1922-09 | Vocalion; by age only | [78_it-came-upon-the-midnight-clear_aeolian-m](https://archive.org/details/78_it-came-upon-the-midnight-clear_aeolian-mixed-quartet-h-s-willis_gbia0046996b) | ○ Spare |
| The First Nowell | Werrenrath, Lyric Quartet | 1914-07-24 | Library of Congress National Jukebox; Public Domain Mark on page | [loc-jukebox-10792-the-first-nowell](https://archive.org/details/loc-jukebox-10792-the-first-nowell) | ★ |
| The First Nowell | The Carol Singers, with orchestra | 1916 | Edison; by age only | [78_the-first-nowell_the-carol-singers_gbia00](https://archive.org/details/78_the-first-nowell_the-carol-singers_gbia0082923a) | ○ Spare |
| God Rest Ye Merry, Gentlemen | The Carol Singers | 1917-07-11 | Edison; by age only | [edison-50447_01_5677](https://archive.org/details/edison-50447_01_5677) | ★ Quiet surface, clean |
| God Rest Ye, Merrie Gentlemen | Shannon Four | 1920 | Pathe Actuelle; by age only | [78_god-rest-ye-merrie-gentlemen_shannon-four](https://archive.org/details/78_god-rest-ye-merrie-gentlemen_shannon-four-traditional-melody_gbia0166361b) | ○ Spare |
| We Three Kings (Hopkins) | The Carol Singers | 1917-07-09 | Edison; by age only | [edison-50447_01_5672](https://archive.org/details/edison-50447_01_5672) | ★ Only good one found |
| O Tannenbaum | Alma Gluck and Paul Reimers, in German | 1915-04-29 | Library of Congress National Jukebox; Public Domain Mark on page | [loc-jukebox-13187-der-tannenbaum](https://archive.org/details/loc-jukebox-13187-der-tannenbaum) | ★ |
| O Tannenbaum | Nebe Quartett | 1907 | Edison cylinder; public domain licence link on page | [EDIS-SRP-0194-08](https://archive.org/details/EDIS-SRP-0194-08) | ○ Cylinder, loud and rough |
| Medley of carols | Columbia Brass Quartette | 1910-11-30 | Library of Congress National Jukebox; Public Domain Mark on page | [loc-jukebox-733638-medley-of-christmas-carol](https://archive.org/details/loc-jukebox-733638-medley-of-christmas-carols) | ★ Brass: for the park. Name each tune before use |
| Christmas Bells | Schuetze, Stehl, Buttschardt; instrumental | 1910-11-30 | Library of Congress National Jukebox; Public Domain Mark on page | [loc-jukebox-733583-christmas-bells](https://archive.org/details/loc-jukebox-733583-christmas-bells) | ○ Composer not confirmed |
| Hark! The Herald Angels Sing (Mendelssohn) | Howard Kopp; instrumental | 1917-09-05 | Library of Congress National Jukebox; Public Domain Mark on page | [loc-jukebox-657423-hark-the-herald-angels-si](https://archive.org/details/loc-jukebox-657423-hark-the-herald-angels-sing) | ★ |
| O Come, All Ye Faithful | Trinity chimes, artist not named | 1919 | Emerson; by age only | [78_trinity-chimes-come-all-ye-faithful-adest](https://archive.org/details/78_trinity-chimes-come-all-ye-faithful-adeste-fideles_gbia0469982b) | ★ Church bells: from far over the woods |
| Christmas Carols, part 1 | H.M. Irish Guards Band | 1922 | Meloto; by age only | [78_christmas-carols-part-1_hm-irish-guards-b](https://archive.org/details/78_christmas-carols-part-1_hm-irish-guards-band_gbia0537936a) | ○ British pressing; name each tune before use |

**Not found:** a free recording of What Child Is This, and of Carol of the Bells. For the second, the tune (Leontovych, first sung in 1916) is free but the
well-known English words (Wilhousky, 1936) are not. Both can be played by our own code on the bridge's CC0 piano or bowed notes.
