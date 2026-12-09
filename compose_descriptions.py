from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "spot_spell"))
from vlm_tal.normalize import split_spin_seq_level

COUNT_WORD = {1: "single", 2: "double", 3: "triple", 4: "quadruple"}


def _atom_parts(atom: str, ydoc: dict, stems: dict) -> tuple[str, str, str, str]:
    ymeta = ydoc["meta"]
    n = int(atom[0])
    jtype = atom[1:]
    if jtype not in stems:
        raise KeyError(
            f"jump type '{jtype}' (from atom '{atom}') missing in yaml jump_stems"
        )
    stem = stems[jtype]
    if jtype == "A":
        rot = ydoc["axel_rotation_phrase"][str(n)]
    else:
        rot = ydoc["rotation_phrase"][str(n)]
    landing = stem.get("landing", ymeta["landing_phrase"])
    return (stem["approach"], stem["takeoff"], rot, landing)


def _single_jump_texts(atom: str, ydoc: dict, stems: dict) -> list[str]:
    ymeta = ydoc["meta"]
    approach, takeoff, rot, landing = _atom_parts(atom, ydoc, stems)
    n = int(atom[0])
    stem = stems[atom[1:]]
    display = f"{COUNT_WORD.get(n, str(n))} {stem['name']}"
    tmpl = ymeta["jump_template"]
    form_a = tmpl["form_a"].format(
        approach=approach, takeoff=takeoff, rotation=rot, landing=landing
    )
    form_b = tmpl["form_b"].format(
        name=display, approach=approach, takeoff=takeoff, rotation=rot, landing=landing
    )
    return [form_a, form_b]


def _combo_jump_texts(atoms: list[str], ydoc: dict, stems: dict) -> list[str]:
    ymeta = ydoc["meta"]
    clauses = []
    for atom in atoms:
        approach, takeoff, rot, landing = _atom_parts(atom, ydoc, stems)
        clauses.append(f"{approach}, {takeoff}, {rot}, {landing}")
    join = ymeta.get("combo_join", " immediately followed by ")
    tail = ymeta.get("combo_tail_note", " with no steps in between")
    sentence = "A figure skater " + join.join(clauses) + tail + "."
    return [sentence]


def _with_level_phrase(
    base_texts: list[str], level: str | None, level_phrases: dict[str, str]
) -> list[str]:
    if level is None:
        return list(base_texts)
    phrase = level_phrases[level].strip()
    return [
        f"{text.rstrip().rstrip('.')}. {phrase.rstrip().rstrip('.')}."
        for text in base_texts
    ]


def build_fine_texts(name: str, coarse: str, ydoc: dict) -> list[str]:
    if coarse == "jump":
        atoms = [part for part in name.split("+") if part]
        if len(atoms) == 1:
            return _single_jump_texts(atoms[0], ydoc, ydoc["jump_stems"])
        return _combo_jump_texts(atoms, ydoc, ydoc["jump_stems"])
    family, level = split_spin_seq_level(name)
    if coarse == "spin":
        return _with_level_phrase(
            ydoc["spins"][family]["visual_desc"], level, ydoc["spin_level_phrases"]
        )
    if coarse == "sequence":
        texts = ydoc["sequences"][family]["visual_desc"]
        if family == "ChSq":
            return list(texts)
        return _with_level_phrase(texts, level, ydoc["step_level_phrases"])
    raise ValueError(f"Unknown coarse category {coarse!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--yaml", type=Path, default=ROOT / "assets/class_descriptions.yaml"
    )
    args = parser.parse_args()
    descriptions = yaml.safe_load(args.yaml.read_text())
    label_map = json.loads((ROOT / "assets/labels/label_map_fine.json").read_text())
    coarse_map = json.loads((ROOT / "assets/labels/fine_to_coarse.json").read_text())
    output = [
        {
            "fine_id": index,
            "name": name,
            "coarse": coarse_map[name],
            "texts": build_fine_texts(name, coarse_map[name], descriptions),
        }
        for name, index in sorted(label_map.items(), key=lambda item: item[1])
    ]
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
