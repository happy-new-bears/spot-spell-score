# Atom definitions

The class-to-atom matrix has shape `[205, 19]`. Rows follow `../labels/label_map_fine.json`; columns follow `atom_names.json`. `atom_table.csv` is the same mapping in readable form.

| Columns | Meaning | Values |
| --- | --- | --- |
| `jt_T, jt_S, jt_Lo, jt_F, jt_Lz, jt_A, jt_Eu` | Occurrences of each jump type in the element | Integer counts |
| `rot_pos1, rot_pos2, rot_pos3` | Nominal revolution count at each sub-jump position, parsed from its code | 1–4; zero for an absent position |
| `n_subjumps` | Number of sub-jumps | 1–3 |
| `spin_flying` | Flying entry | 0 or 1 |
| `spin_change_foot` | Change of spinning foot | 0 or 1 |
| `spin_camel, spin_sit, spin_upright, spin_layback, spin_combo` | Spin-family attributes | 0 or 1 |
| `spin_level` | Technical level | Basic = 0; Levels 1–4 = 1–4 |

Jump and spin classes use these attributes. Sequence rows are zero, so their text prototypes remain unchanged.

The learned prototype is `normalize(text_prototype + alpha * atom_row @ atom_patch)`, with `alpha = 0.1` and a trainable `[19, 2048]` patch table. The patch table is initialized to zero and its trained values are included in `checkpoints/spot_spell.pt`.

`spot_spell/vlm_tal/atoms.py` and `spot_spell/vlm_tal/normalize.py` define the class-name parsing and matrix construction.
