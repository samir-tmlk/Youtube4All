# packs/asl-starter/avatars — VRM 1.0 Skins (Track A)

`skins.json` declares the avatar skins offered by the extension's `SkinRegistry`.
The default skin is the built-in procedural mannequin (CC0), so the extension works
with zero binary assets.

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
- **Budget:** 51,685 triangles in 6 draw calls, 4.6 MB. The head has 17,000 and each hand 7,600, because that is
  where signs are read; arms, trousers and shoes are kept light. Only the part of the face that expressions move carries
  the 46 face shapes. Skin and outfit use one 2048 px texture each.
- **Sleeves:** shirt vertices near the arm carry the joint weights of the skin under them, so a raised or twisted
  arm cannot push skin through the sleeve; `tests/sleeves.test.ts` plays every sign to check it.
- **Eyes:** real eyeballs (mesh `eyes`, procedural texture) that turn with the `l_eye` / `r_eye` joints; the engine drives
  them as the VRM bones `leftEye` / `rightEye`, and the lids follow.
- Attributes are stored as small integers (`KHR_mesh_quantization`), which `GLTFLoader` reads without a decoder.
- `MhrAvatar` (`packages/extension/src/core/engine/mhrAvatar.ts`) drives any GLB that keeps the MHR joint names.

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
