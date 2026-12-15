# Third-Party Notices

Panthera's own source code is licensed under the GNU Affero General Public
License v3.0 (see [`LICENSE`](LICENSE)). The components listed below are
**not** authored by the Panthera developers, are **not** covered by the AGPL-3.0,
and remain subject to their own licence terms.

---

## SpliceAI (Illumina, Inc.)

- **Files in this repository / distribution:** `src/panthera/models/spliceai.pb`
  (installed as `panthera/models/spliceai.pb`)
- **Upstream project:** https://github.com/Illumina/SpliceAI
- **Copyright:** © Illumina, Inc.
- **Licence of the trained models:** Creative Commons Attribution-NonCommercial
  4.0 International (CC BY-NC 4.0) —
  https://creativecommons.org/licenses/by-nc/4.0/
- **Licence of the upstream SpliceAI source code:** PolyForm Strict License
  1.0.0 — https://polyformproject.org/licenses/strict/1.0.0/
- **Changes made:** the SpliceAI trained model weights released by Illumina
  were converted into a single frozen TensorFlow graph (`spliceai.pb`) so they
  can be loaded by Panthera. No retraining was performed.

**Non-commercial use only.** In accordance with CC BY-NC 4.0, the SpliceAI
model file may not be used for commercial purposes. Selecting the `spliceai`
model in Panthera (e.g. `--model spliceai` or `load_model("spliceai")`) is
subject to these terms. Users who require commercial use must obtain a licence
directly from Illumina. Panthera's own model (`modelp`) is not affected by
this notice.

Illumina does not endorse Panthera. The SpliceAI model is provided by its
licensor "as is", without warranties of any kind.

If you use the SpliceAI model, please cite:

```txt
Jaganathan, K., Kyriazopoulou Panagiotopoulou, S., McRae, J.F., et al.
Predicting Splicing from Primary Sequence with Deep Learning.
Cell 176(3), 535-548.e24 (2019). https://doi.org/10.1016/j.cell.2018.12.035
```
