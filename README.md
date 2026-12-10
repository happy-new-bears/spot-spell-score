# Spot, Spell, Score: Rule-Aligned Fine-Grained Figure Skating Assessment

[Project page](https://happy-new-bears.github.io/spot-spell-score/) · [Models and exemplars](https://huggingface.co/happy-new-bears/spot-spell-score) · [Features and annotations](https://huggingface.co/datasets/happy-new-bears/spot-spell-score-features)

The pipeline takes pre-extracted visual, optical-flow, and skeleton features as input. **Spot** predicts temporal intervals and three coarse categories: jump, spin, and sequence. **Spell** retrieves exact element names from 205 classes. **Score** predicts execution grades and element scores, then sums element scores into the program Technical Element Score (TES).

Training runs in two stages: train **Spot + Spell** jointly, export their predictions, then train **Score** using those predictions.

## Installation

Use Python 3.10 or later and install the dependencies in a virtual environment:

```bash
git clone https://github.com/happy-new-bears/spot-spell-score.git
cd spot-spell-score
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Select the PyTorch build for your CUDA environment when training on a GPU. The release was checked with Python 3.12 and PyTorch 2.10.

## Hugging Face resources

| Resource | Hugging Face repository | Local directory |
| --- | --- | --- |
| Checkpoints, exemplar bank, and encoded text prototypes | [happy-new-bears/spot-spell-score](https://huggingface.co/happy-new-bears/spot-spell-score) | `resources/` |
| Input features, corrected annotations, splits, and exported predictions | [happy-new-bears/spot-spell-score-features](https://huggingface.co/datasets/happy-new-bears/spot-spell-score-features) | `data/` |

Download both repositories:

```bash
python download.py
```

Download them individually:

```bash
python download.py --only models --model-dir resources
python download.py --only data --data-dir data
```

The downloader selects the released revisions recorded in `download.py`.

### Model files

| Path in the model repository | Usage |
| --- | --- |
| `checkpoints/spot_spell.pt` | Spot + Spell weights |
| `checkpoints/score.pt` | Score weights |
| `exemplars/score_exemplars.pt` | Encoded training exemplars paired with the Score checkpoint |
| `assets/text/proto_fine.npy` | 205 encoded exact-name prototypes |
| `assets/text/proto_coarse.npy` | Three encoded coarse-category prototypes |
| `assets/text/proto_bg.npy` | Encoded background prototype |
| `assets/text/proto_index.json` | Prototype names, row indices, and coarse-category mapping |
| `assets/atoms/atom_matrix.npy` | Class-to-atom matrix with shape `[205, 19]` |

### Dataset layout

```text
data/
├── qwen_l25_s25/           # context embeddings and timing metadata
├── qwen_l5_s5/             # detail embeddings and timing metadata
├── i3d_flow/               # optical-flow embeddings, timestamps, and frame rates
├── skeleton_hrnet2d/       # 2D keypoints, confidence scores, and image-size metadata
├── annotations/           # corrected FineFS annotations
├── predictions/
│   └── spot_spell/        # released temporal intervals and fine-name candidates
└── metadata/
    ├── splits.json        # 933 training programs and 234 test programs
    ├── tal_annotations.json
    ├── index_gt.csv
    ├── index_score.csv
    ├── corrupt_skeleton.txt
    └── dataset_info.json
```

The two Qwen banks contain `[T, 2048]` arrays; optical-flow embeddings have shape `[T, 1024]`. Skeleton files contain `[T, 17, 2]` keypoints and per-joint confidence scores.

We clean the original FineFS annotations by standardizing coarse categories and element names against the ISU Scale of Values, separating REP/COMBO calls from names, and correcting verifiable judge-grade, score-arithmetic, and temporal-boundary errors.
Irreconcilable records are removed; missing or unusable judge grades are flagged and excluded from grade supervision.

## Test with released weights

Run the full pipeline on the test split:

```bash
python test.py --device cuda
```

This command loads `resources/checkpoints/spot_spell.pt`, exports Spot + Spell predictions, then loads `resources/checkpoints/score.pt` and `resources/exemplars/score_exemplars.pt` for scoring.

Run Score using the released Spot + Spell predictions:

```bash
python test.py --stage score --device cuda
```

Run Spot + Spell:

```bash
python test.py --stage spot-spell --device cuda
```

Use `--device cpu` for CPU inference. Set resource locations with `--data-dir`, `--model-dir`, and `--output-dir`:

```bash
python test.py --stage score \
    --data-dir /path/to/features \
    --model-dir /path/to/models \
    --output-dir outputs \
    --device cpu
```

Results are written to:

| Output | Contents |
| --- | --- |
| `outputs/spot_spell/predictions/<video_id>.json` | Temporal intervals, coarse classes, and top-three exact-name candidates |
| `outputs/spot_spell/spot_spell_metrics.json` | Coarse and fine detection mAP |
| `outputs/test/element_predictions.csv` | Element names, execution-grade predictions, and element scores |
| `outputs/test/program_predictions.csv` | Program TES predictions |
| `outputs/test/matched_elements.csv` | Temporal matches used for element metrics |
| `outputs/test/metrics_summary.json` | Element and program metrics |

## Training

### 1. Train Spot + Spell and export predictions

```bash
python train.py --stage spot-spell --device cuda
```

The command jointly trains temporal localization, three-way coarse classification, and 205-class exact naming using `configs/spot_spell.yaml`. It saves `outputs/spot_spell/best.pt`, then exports predictions for both splits to `outputs/spot_spell/predictions/`.

### 2. Train Score and export exemplars

```bash
python train.py --stage score \
    --predictions-dir outputs/spot_spell/predictions \
    --device cuda
```

This command matches predicted intervals to training annotations, builds `outputs/score/index_score.csv`, and trains Score with `configs/score.yaml`. It saves `outputs/score/best.pt` and encodes its training exemplars into `outputs/score/exemplars/score_exemplars.pt`.

To train Score with the published Spot + Spell predictions:

```bash
python train.py --stage score --device cuda
```

Training options include `--config`, `--epochs`, `--batch-size`, and `--num-workers`. The two stage configurations specify learning rates, schedules, and checkpoint selection.

### 3. Test trained checkpoints

```bash
python test.py \
    --spot-checkpoint outputs/spot_spell/best.pt \
    --score-checkpoint outputs/score/best.pt \
    --exemplars outputs/score/exemplars/score_exemplars.pt \
    --device cuda
```

## Load the checkpoint and exemplar bank

The Score checkpoint and exemplar bank are stored separately. The bank contains encoded training references, their judge grades, row indices, and the checkpoint SHA-256.

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("score").resolve()))
from finefs.model import FineFSModel
from score.resources import load_score_resources, cached_voting_context

model, bank = load_score_resources(FineFSModel(), "resources", device="cpu")
context = cached_voting_context(bank, query_rows, device="cpu")
grades, tiers = context.voted_goe(model, element_hidden, element_names, coarse_classes)
```

Here `query_rows` contains each element's `element` and `cc` fields. `element_hidden` is the `h` tensor returned by Score; `element_names` and `coarse_classes` follow its batch order. The loader checks that the bank matches the checkpoint.

## Class descriptions and Atom Patch

- `assets/class_descriptions.yaml`: jump stems, composition templates, spin descriptions, and sequence descriptions.
- `assets/labels/label_map_fine.json`: 205 exact names and their class indices.
- `assets/labels/fine_to_coarse.json`: exact-name to coarse-category mapping.
- `assets/text/class_descriptions.json`: the composed text descriptions for all 205 classes, in class-index order.
- `assets/atoms/atom_names.json` and `atom_table.csv`: atom column definitions and the readable class-to-atom mapping.
- `assets/atoms/README.md`: atom values and the prototype update formula.
- `spot_spell/vlm_tal/atoms.py`: atom matrix construction.

Generate the descriptions in class-index order:

```bash
python compose_descriptions.py > class_descriptions.json
```

Load the released encoded prototypes and their index:

```python
import json
import numpy as np

prototypes = np.load("resources/assets/text/proto_fine.npy")
with open("resources/assets/text/proto_index.json") as stream:
    prototype_index = json.load(stream)
```

## Repository layout

```text
train.py                  # two-stage training entry
test.py                   # feature-to-result test entry
download.py               # Hugging Face resource download
runtime.py                # resource paths and stage orchestration
configs/                  # Spot + Spell and Score configurations
spot_spell/               # localization and exact naming
score/                    # scoring, training pairs, and exemplar loading
assets/                   # class descriptions, labels, atom definitions
```

## Contact

Han Hu: [hxh347@student.bham.ac.uk](mailto:hxh347@student.bham.ac.uk) · Dongheng Lin: [dxl594@student.bham.ac.uk](mailto:dxl594@student.bham.ac.uk) · Jianbo Jiao: [j.jiao@bham.ac.uk](mailto:j.jiao@bham.ac.uk)
