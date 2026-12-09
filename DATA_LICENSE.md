# Data and model notices

The approved samples are GRID speaker 4 clips pbai2s, swab5p and sbwh4s.
The videos and reference sentences come from Martin Cooke, Jon Barker,
Stuart Cunningham and Xu Shao, *The Grid Audio-Visual Speech Corpus*
(2006), version 1.0. [Dataset and attribution](https://doi.org/10.5281/zenodo.3625687).
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

Each clip was retrieved from the licensed Zenodo archive and verified against
its allowlisted SHA-256. This Space adapts the source to video-only files by
removing audio, metadata and chapter tracks, and encodes a separate silent
browser preview. The image frames used for inference were verified against
the original decoded frames. The authors do not endorse this adaptation.

The YuNet detector is redistributed under its original MIT notice in
YUNET-LICENSE. [OpenCV Zoo model](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet).

The ForensicML inference state is exported from the longer-trained pilot
with its original learned parameters and the same calibration rule.
