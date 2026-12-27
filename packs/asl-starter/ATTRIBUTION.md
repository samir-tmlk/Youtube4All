# Attribution — PopSign ASL v1.0 (CC BY 4.0)

This sign language pack contains 3D VRM 1.0 skeletal animations retargeted from
MediaPipe Holistic landmark sequences in the **PopSign ASL v1.0** dataset
(also distributed via the Google Isolated Sign Language Recognition benchmark).

- **Original Dataset Creators:** Georgia Institute of Technology, National Technical
  Institute for the Deaf (NTID), Deaf Professional Arts Network (DPAN), and Google.
- **Original License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
  https://creativecommons.org/licenses/by/4.0/
- **Modifications Made:** Automated candidate quality filtering, shoulder-width
  coordinate normalization to VRM 1.0 Y-up meters, One-Euro temporal smoothing,
  quaternion hemisphere continuity enforcement, and biomechanical quality validation
  via `youtube4all-motion-pipeline`. Mouth movements were added: they are generated from
  the English word (`youtube4all-add-mouthing`) and do not come from the signers.
