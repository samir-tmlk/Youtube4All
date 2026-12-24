# packs/asl-starter/avatars — VRM 1.0 Skins (Track A)

`skins.json` declares the avatar skins offered by the extension's `SkinRegistry`.
New installs of the extension show the realistic avatar (`woman-a`). `default_skin_id` is the
fallback: the built-in procedural mannequin (CC0), which works with zero binary assets.

## Adding an open-licensed VRM skin

1. Drop the `.vrm` file in this directory (VRM 1.0 preferred; VRM 0.x is auto-converted).
2. Add an entry to `skins.json`:

   ```json
   {
     "skin_id": "my-skin",
     "display_name": "My Skin",
     "kind": "vrm",
     "file": "my-skin.vrm",
     "license": "CC0-1.0",
     "author": "Author Name",
     "source_url": "https://example.org/where-it-came-from"
   }
   ```
3. Rebuild the extension. Every file in this directory is copied to `avatars/` in the
   extension bundle and exposed as a web-accessible resource.

## The realistic avatar (`woman-a.glb`, kind `mhr`)

- **Body, skeleton and face shapes:** Meta's [Momentum Human Rig](https://github.com/facebookresearch/MHR)
  v1.2.2 (LOD 0, simplified), Apache-2.0, see `MHR-LICENSE.txt`. Modified: fitted to a fictional face and build, slimmer
  arms, face shapes renamed to ARKit names, and clothes, shoes and hair derived from the body mesh.
- **Textures:** painted for this model with Meta's Muse Image 2.0. The character is fictional.
- **Fine detail:** fingernails, eyelashes (they follow every eyelid shape), fabric folds, collar and cuffs, and normal and
  roughness maps are added by `packages/extension/scripts/avatar/polish.py`, which also evens out light painted into the
  textures. It needs the file as it was before (`git show 9f0efcf:packs/asl-starter/avatars/woman-a.glb`) and leaves
  body, skeleton and face shapes unchanged, so signs and contacts stay the same.
- **Budget:** 54,605 triangles in 8 draw calls, 5.3 MB. The head has 17,000 and each hand 7,600, because that is
  where signs are read; arms, trousers and shoes are kept light. Only the part of the face that expressions move carries
  the 46 face shapes. Skin and outfit use one 2048 px
  colour texture each, plus relief and roughness.
- **Sleeves:** shirt vertices near the arm carry the joint weights of the skin under them, so a raised or twisted
  arm cannot push skin through the sleeve; `tests/sleeves.test.ts` plays every sign to check it.
- **Eyes:** real eyeballs (mesh `eyes`, procedural texture) that turn with the `l_eye` / `r_eye` joints; the engine drives
  them as the VRM bones `leftEye` / `rightEye`, and the lids follow.
- Attributes are stored as small integers (`KHR_mesh_quantization`), which `GLTFLoader` reads without a decoder.
- `MhrAvatar` (`packages/extension/src/core/engine/mhrAvatar.ts`) drives any GLB that keeps the MHR joint names.

## The second realistic avatar (`woman-b.glb`, kind `mhr`)

Modelled in Blender from `woman-a.glb`: same body and skeleton, so every sign works on it unchanged. `woman-a` stays the
reference, the default and the fallback. No point of the body is more than 3 mm from `woman-a` (`compare.py` measures it).

- **Arms and hands:** a finer mesh, most of all at the elbow. The joint weights of elbows, wrists and thumb bases are
  fitted to letters, digits and signs of this pack (`poses.mjs`, `deform.py`). Creases, palm lines, knuckle wrinkles, tendons,
  veins and pores are in the normal map (`paint.py`); the space between the fingers is in the occlusion channel.
- **Light** (`light.py`): Cycles in Blender traces how the lamps of the extension and a soft sky fall on head, neck and
  shirt, and a soft part of that shade is painted into the colour textures. The live lamps do the rest. Arms and hands
  only get the sky part, because they turn while signing and a painted shadow would turn with them.
- **Face skin** (`paint_head.py`): the face texture of `woman-a`, with the difference between its light and dark side
  evened out, then the traced shade, pores, relief, a slightly oily forehead and nose, and inner lips painted without
  the dark gap of the original. Creases and eye sockets are in the occlusion channel; `mhrAvatar.ts` lets them darken
  warmly, as light between skin does.
- **Resting face** (`resting` in `look.py`): a hint of a smile, taken from the face shapes. Every shape still ends
  where it did at full strength.
- **Expressions** (`head.py`): `noseSneer`, `browDown`, `mouthUpperUp`, `browInnerUp`, `mouthFrown` and `cheekSquint` are
  stronger, to be readable when small. Raised brows are lifted most at their inner ends, which looks open and not cross.
  A smile also lifts the cheeks and lower lids, a frown also pushes up the chin (`ALONG_WITH`), and closed lips stay
  closed in both (`seal`). `mouthClose` and `tongueOut` are new. `mouthClose` is a correction for an open jaw, so
  `mhrAvatar.ts` never lets it exceed `jawOpen`. Face shapes fade out before the neck, which does not follow them.
- **Mouth:** modelled teeth, gums, tongue and mouth cavity. The lower teeth and the tongue follow `jawOpen` and the
  other jaw shapes with their own face shapes, because the engine never turns the jaw joint.
- **Eyes:** real eyeballs with a drawn iris and sclera and a clear coat; the normals of the cornea are rounder than its
  surface, so it catches the light while the lids still close over it. The pupils point 10.7 degrees down, as in
  `woman-a`: the lids are modelled around that, and `compare.py` checks that the pupils stay in the middle between them.
- **Hair:** combed back into a curly puff. It lies flat on the head, where hands touch it. The hairline is painted on the
  skin and gets denser towards the hair mesh, which starts further back in the same colour. Cards with single hairs
  soften every outline.
- **Shirt** (`paint_cloth.py`): the shape of the shirt of `woman-a`, unchanged, in plain white (`shirt` in `look.py`). Folds, seams, stitches, knit and the
  traced shade are painted.
- **Budget:** just under 80,000 triangles in 10 draw calls, 7.2 MB. Both are at their limit: anything new has to replace something.
- **Build:** one command, repeatable up to the rounding of the graphics card in the traced light, from `packages/extension` (needs Blender 4 or newer and `uv`):

  ```sh
  uv run --no-project --python 3.12 --with numpy --with scipy --with pillow python scripts/avatar/build.py
  ```

  `woman_b.py` runs the modelling stages inside Blender, `assemble.py` puts the meshes into a copy of `woman-a.glb` (its
  skeleton, skin and inverse bind matrices are never exported from Blender), and `compare.py` fails on any
  difference that would break a sign. Name an avatar (`woman-b` or `man-a`) to build only that one. The `.blend` file is written to `dist/avatar`, which git ignores.
  `npm run stills -- --out DIR` draws the avatars side by side under the extension's own light.
- **Sources:** everything in `woman-a.glb` (see above). The rest is computed by the scripts here; no other model, scan
  or picture is used. Free models were looked at in December 2026 and left out: realistic heads were non-commercial, had
  unclear terms or showed a real person, and the CC0 ones looked less real than this.

## The realistic man (`man-a.glb`, kind `mhr`)

A fictional man of about 30 on the same skeleton, so every sign works on him unchanged. He is built by the same command.

- **Body** (`man_shape.py`): both bodies come from the Momentum Human Rig, whose identity shapes move the surface and never the
  joints. `man_shape.bin` holds the difference between the identity of `woman-a` and his, at 18,594 points of the surface;
  `man_a.py` moves the finished meshes of `woman-b` by it. Hands stay within 1 mm of `woman-a`. Face, arms and torso
  differ by up to 24 mm, on purpose. The front of his chest and neck is held back (`FRONT`), because signs were solved
  on her body and hands pass close to it; with the full depth of the shape, two signs went through him.
- **Skin** (`paint_man.py`): the skin of `woman-b` with his own brows, stubble, lips and hairline, painted in the space of her
  head (`canon` in `man_a.py`), so that the texture fits both. The light is traced on his own shape.
- **Hair:** short curls that stand on the skull of the body model, not on the hairdo of `woman-a`.
- **Clothes:** the same shirt and trousers, fitted to his body, with the collar closed to a crew neck.
- **Expressions, mouth and eyes:** those of `woman-b`; face shapes move as far as they do on her.
- **Budget:** 79,318 triangles in 10 draw calls, 7.5 MB.
- **Sources:** `woman-a.glb` and the identity shapes of MHR v1.2.2 (`mhr-assets-v1-lod0.zip`, Apache-2.0, see
  `MHR-LICENSE.txt`). The download is only needed to change his body, not to build him.

### Licensing rules
- Only commit skins whose license allows redistribution (CC0, CC-BY-4.0, or a VRM
  license whose `allowRedistribution` / `modification` terms permit it).
- Record `license`, `author` and `source_url` for every skin.
- Never commit avatars derived from non-commercial datasets or SMPL-X weights.

### Facial expressions
Skins that ship all 52 ARKit blendshapes as custom VRM expressions ("perfect sync")
get full-fidelity non-manual markers. Other skins fall back automatically to the
standard VRM 1.0 presets (`happy`, `angry`, `sad`, `surprised`, `aa`, `ou`, ...).

Users can also load any VRM by URL from the extension popup (registered at runtime
as the `custom` skin; nothing is uploaded anywhere).
