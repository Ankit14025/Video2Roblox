# Visual Reconstruction Audit & Prototype Report

Date: 2026-12-17
Prototype Directory: `experimental/visual_reconstruction_prototype/`

---

## 1. Codebase Audit — Exact Causes of Poor Visual Results

### 1.1 Character Reconstruction Limitations
- **Cube-based geometry** (`backend/app/modules/character_recon/blender_r15_script.py:28-40, 99-131`): `_add_box_part` uses `primitive_cube_add` with a small `0.025` bevel for every R15 part, `Head`, `HairCrown`, and `HairBack`.
- **Hardcoded proportions** (`backend/app/modules/clothing_appearance/analyzer.py:397-402`, `_map_to_r15`): `BodyHeightScale` and `HeadScale` are hardcoded to `1.0` for all characters; only `BodyWidthScale` varies slightly.
- **Flat single-RGB materials** (`blender_r15_script.py:16-25`, `_make_material`): Assigns a single uniform RGB color per material without UV-mapped clothing patterns, stripes, collars, or shoe/sole separation.
- **Workbench rendering** (`blender_r15_script.py:141`): Uses `BLENDER_WORKBENCH` (`color_type="MATERIAL"`), which ignores image textures and realistic lighting/shadows.

### 1.2 Environment Reconstruction Limitations
- **Hardcoded room dimensions & layout** (`backend/app/modules/environment_recon/analyzer.py:101, 117-214`): `room_w, room_h, room_d = 28.0, 11.0, 18.0` and all architectural positions (`arch_door_left`, `arch_window_left`, `arch_window_right`, `arch_center_column`) are fixed constants rather than derived from `win_boxes` (`analyzer.py:109-114`) or horizon/perspective lines.
- **Ignored textures in Workbench** (`backend/app/modules/environment_recon/blender_env_script.py:83-85`): `BLENDER_WORKBENCH` with `color_type="MATERIAL"` ignores `floor_texture.png`, leaving the floor a flat solid brown.
- **Hardcoded camera** (`blender_env_script.py:103`): `preview_perspective_path` uses fixed coordinates `Vector((11.5, -13.5, 9.2))` rather than matching the source video's camera elevation and focal length.
- **Synthetic unit test frames** (`backend/tests/test_milestone3.py:18-48`): Uses synthetic `np.full` solid-color images rather than real extracted video frames.

---

## 2. Prototype Improvements Implemented

### 2.1 Video Character Prototype (`character_prototype/`, `unresolved_001`)
- **Data-driven proportions** (`extractor.py:estimate_character_proportions`): Measures head, shoulder, waist, and hip widths across 4 foreground-segmented frames (`BodyHeightScale=0.967`, `BodyWidthScale=0.814`, `BodyDepthScale=0.75`, `HeadScale=0.956`).
- **Multi-frame UV texture extraction** (`extractor.py:extract_clothing_and_appearance_textures`): Extracts foreground-masked upper-top texture, vertical-striped skirt texture, visible lower-leg skin tone (`skin_observed_from_video=True`), and shoe/sole colors.
- **Sculpted R15 mesh + EEVEE** (`blender_char_proto.py`): Rounded UV-sphere head + neck, volumetric shoulder-length bob hair framing the face, tapered long-sleeve arms, white waistband, flared pleated skirt cone with cylindrical vertical UVs, bare calves, and sneakers with white soles, plus validated `unresolved_001_proto.rbxmx` (`16` parts, `15` `Motor6D`s).

### 2.2 Uploaded Anime Character Build (`anime_character_proto/`, `gojo_casual_r15`)
- Built from the uploaded reference (`media_1797450859327_b1ca8595.jpg`): sculpted spiky white hair (14 angled tufts + bangs), round dark-tinted sunglasses with metallic rims & bridge, custom UV-mapped anime face, oversized white long-sleeve sweater, slim black pants, grey-and-white sneakers, and validated `gojo_casual_r15.rbxmx` (`16` parts, `15` `Motor6D`s).

### 2.3 Video-Driven Environment Prototype (`environment_prototype/`, `real_people.mp4`)
- **Horizon & feature detection** (`perspective_analyzer.py:analyze_reference_frame`): Uses `cv2.Canny` + `cv2.HoughLinesP` (`horizon_y_norm=0.4774`), contour detection for windows (`Window_1` at `x=8.81, y=6.36`), and perspective-rectified hardwood plank texture (`floor_planks_video.png`) + wall plaster texture (`wall_plaster_video.png`).
- **Matched camera & EEVEE lighting** (`blender_env_proto.py`): Renders with `BLENDER_EEVEE`, real UV-mapped floor planks (`roughness=0.34`), cool glowing frosted window, baseboard trim, structural column, and matched elevated corner camera.

---

## 3. Honest Visual Evaluation (No Fabricated Scores)

### Character Prototype (`character_comparison.png`)
- **What matches**: Overall slender silhouette and height/width proportions; dark shoulder-length bob framing the face; slate-blue long-sleeve top with white waistband; flared pleated skirt with vertical stripes; visible lower-leg skin tone and black sneakers with white soles.
- **What still looks wrong**: The extracted skirt texture is darker than the bright cream highlights in the original video crop due to indoor shadow/median blending; facial features are omitted because no frontal face is visible in `real_people.mp4`.

### Anime Character (`anime_character_comparison.png`)
- **What matches**: Spiky white hair silhouette, round dark sunglasses, confident smile, tall slender proportions, oversized white long-sleeve top, slim black pants, and grey/white sneakers.
- **What still looks wrong**: The oversized sweater uses a smooth cylinder rather than asymmetrical fabric folds/collarbones, and the character is in a neutral A-pose rather than the reference's hand-on-glasses pose.

### Environment Prototype (`environment_comparison.png`)
- **What matches**: Longitudinal hardwood plank floor texture and specular sheen, off-white plaster walls, dark baseboard trim, center-left structural column, left brown door, right frosted window with dark frame and cool glow, and camera elevation/composition.
- **What still looks wrong**: `perspective_analyzer.py` detected only the right frosted window (`Window_1`) and missed the left frosted window because its dark frame touches the left/top border; the right foreground white doorway pillar and top-right red pendant lamp are slightly out of the matched camera's FOV.
