# Upstream models and checkpoints

| Dependency | Source license evidence | Checkpoint distribution decision |
|---|---|---|
| Real-ESRGAN x4plus | BSD-3-Clause at the recorded source revision. BSD source and binary redistribution requires preserving the applicable notices and disclaimer and prohibits implied endorsement. [License](https://github.com/xinntao/Real-ESRGAN/blob/a4abfb2979a7bbff3f69f58f58ae324608821e27/LICENSE) | The [official v0.1.0 asset](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.1.0) is linked for user download. No separate exact-asset grant was verified. |
| Classical SwinIR x4 | Apache-2.0 at the recorded source revision. When applicable, redistribution includes the license, retained notices and NOTICE handling, and marking modified files. [License](https://github.com/JingyunLiang/SwinIR/blob/6545850fbf8df298df73d81f3e8cba638787c8bd/LICENSE) | The [official v0.0 model asset](https://github.com/JingyunLiang/SwinIR/releases/tag/v0.0) is linked for user download. No separate exact-asset grant was verified. |
| Published ZSSR | Reference only. The archived revision's licensing could not be verified from the public revision URL in this review. [Upstream repository](https://github.com/assafshocher/ZSSR) | The local CNN is trained from scratch. No upstream ZSSR code or checkpoint is required or distributed. |

A public download and a source license do not by themselves establish what rights apply to the exact weight files or training data. Keep both pretrained checkpoint binaries out of Git and release attachments. The installation guide links the original releases and provides SHA-256 fingerprints. The project proposals grant no rights over dependencies or upstream assets.
