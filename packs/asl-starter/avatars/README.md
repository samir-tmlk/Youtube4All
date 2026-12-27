# packs/asl-starter/avatars — VRM 1.0 Skins (Track A)

`skins.json` declares the avatar skins offered by the extension's `SkinRegistry`.
New installs of the extension show the realistic avatar (`woman-b`). `default_skin_id` is the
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

## More realistic avatars (`woman-b.glb` and `man-a.glb`, kind `mhr`)

Both stand on the skeleton of `woman-a`: same joints, same places, so every sign works on them unchanged. `woman-b` is the
default for new installs. They were made in Blender from `woman-a.glb`; the scripts are on the branch `track-a/avatar-woman-b`
(`packages/extension/scripts/avatar`).

- **`woman-b`:** no point of face, hands, arms or body is more than 2 mm from `woman-a`. Finer arms and hands, hair combed
  back into a puff, a plain white shirt.
- **`man-a`:** a fictional man of about 30 with short curls and stubble. His body comes from the identity shapes of the
  Momentum Human Rig, which move the surface and never the joints. Hands stay within 1 mm of `woman-a`; face, arms and torso
  differ by up to 24 mm. The front of his chest and neck is kept close to hers, because hands pass close to it in many signs.
- **Face:** the 46 face shapes of `woman-a`, some of them stronger so that they can be read when small, and `tongueOut`. Teeth, gums
  and tongue are modelled and follow the jaw. `mouthCloseOverJaw` is ARKit's `mouthClose`: it brings the lips together over an open
  jaw and would crush them over a shut one. The engine sets `mouthClose` with the jaw shut (mouth shape `puff`), so the
  shape has a name of its own until the engine limits it to `jawOpen`.
- **Mouth of `woman-b`:** teeth, gums, palate, cavity and tongue are made by `packages/extension/scripts/avatar/mouth.py`, which
  works on the finished file and needs no Blender. Every crown is modelled on its own. How much light gets past the lips is
  computed for some 50 mouth shapes and stored as vertex colours that change with the face shapes (`COLOR_0` morph targets),
  so teeth are in shade behind lips that barely part and brighten as the mouth opens. Lower teeth and tongue follow
  86% of `jawOpen`, or the lower lip would hide them. `man-a` still has the older mouth.
- **Lips of `woman-b`:** `packages/extension/scripts/avatar/lips.py` rebuilds `mouthPucker` (a U: a small bud with a gap in the middle)
  and `mouthFunnel` (an O: a round, open ring), so that the two can be told apart. Run it before `mouth.py`.
- **Light:** soft shade traced in Blender (Cycles) is part of the colour textures; the live lamps do the rest.
- **Budget:** just under 80,000 triangles in 10 draw calls each; 7.6 MB each.
- **Sources:** `woman-a.glb` (see above) and, for the man, the identity shapes of MHR v1.2.2 (Apache-2.0, see `MHR-LICENSE.txt`).
  No other model, scan or picture is used.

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
