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
  v1.2.2 (LOD 1), Apache-2.0, see `MHR-LICENSE.txt`. Modified: fitted to a fictional face and build, slimmer
  arms, face shapes renamed to ARKit names, and clothes, shoes and hair derived from the body mesh.
- **Textures:** painted for this model with Meta's Muse Image 2.0. The character is fictional.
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
