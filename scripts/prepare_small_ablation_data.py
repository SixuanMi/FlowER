#!/usr/bin/env python3
"""Prepare a small filtered FlowER dataset for pretraining ablation.

This script:
1) filters reactions by an allowed element set,
2) reservoir-samples small train/val/test splits,
3) builds single-molecule pretraining corpora from sampled reactions.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple
from rdkit import Chem
from rdkit import RDLogger

DEFAULT_ALLOWED = ["H", "C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B"]
SPLITS = ("train", "val", "test")
SPLIT_SEED_OFFSET = {"train": 0, "val": 1, "test": 2}

RDLogger.DisableLog("rdApp.*")
PS = Chem.SmilesParserParams()
PS.removeHs = False
PS.sanitize = True


def normalize_element(symbol: str) -> str:
    if not symbol:
        return symbol
    if len(symbol) == 1:
        return symbol.upper()
    return symbol[0].upper() + symbol[1:].lower()


def parse_allowed_elements(raw: str) -> Set[str]:
    elems = [normalize_element(x.strip()) for x in raw.split(",") if x.strip()]
    return set(elems)


@lru_cache(maxsize=1_000_000)
def mol_symbol_tuple(smiles: str):
    mol = Chem.MolFromSmiles(smiles, PS)
    if mol is None:
        return None
    return tuple(sorted({normalize_element(atom.GetSymbol()) for atom in mol.GetAtoms()}))


def remap_atom_map_from_one(smiles: str):
    """Return a SMILES with atom-map numbers remapped to contiguous 1..N."""
    mol = Chem.MolFromSmiles(smiles, PS)
    if mol is None:
        return None
    for idx, atom in enumerate(mol.GetAtoms(), start=1):
        atom.SetAtomMapNum(idx)
    remapped = Chem.MolToSmiles(mol, isomericSmiles=False, allHsExplicit=True)
    # Ensure output is parseable.
    return remapped if Chem.MolFromSmiles(remapped, PS) is not None else None


def reaction_symbol_set(rxn: str):
    reactants, products = rxn.split(">>", 1)
    reactant_syms = mol_symbol_tuple(reactants)
    if reactant_syms is None:
        return None
    product_syms = mol_symbol_tuple(products)
    if product_syms is None:
        return None
    return set(reactant_syms).union(product_syms)


def reservoir_push(
    reservoir: List[str],
    item: str,
    seen_kept: int,
    max_size: int,
    rng: random.Random,
) -> None:
    if max_size <= 0:
        reservoir.append(item)
        return
    if len(reservoir) < max_size:
        reservoir.append(item)
        return
    idx = rng.randint(0, seen_kept - 1)
    if idx < max_size:
        reservoir[idx] = item


def sample_reaction_split(
    path: Path,
    allowed: Set[str],
    max_lines: int,
    rng: random.Random,
) -> Tuple[List[str], Dict[str, int], Counter]:
    sampled: List[str] = []
    disallowed_counter: Counter = Counter()
    stats = {
        "raw_total": 0,
        "empty": 0,
        "malformed": 0,
        "rdkit_parse_failed": 0,
        "rejected_disallowed_elements": 0,
        "kept_before_sampling": 0,
    }

    with path.open("r") as f:
        for raw in f:
            stats["raw_total"] += 1
            line = raw.strip()
            if not line:
                stats["empty"] += 1
                continue

            rxn = line.split("|", 1)[0]
            if ">>" not in rxn:
                stats["malformed"] += 1
                continue

            elements = reaction_symbol_set(rxn)
            if elements is None:
                stats["rdkit_parse_failed"] += 1
                continue

            disallowed = elements - allowed
            if disallowed:
                stats["rejected_disallowed_elements"] += 1
                disallowed_counter.update(disallowed)
                continue

            stats["kept_before_sampling"] += 1
            reservoir_push(
                sampled,
                line,
                stats["kept_before_sampling"],
                max_lines,
                rng,
            )

    stats["sampled"] = len(sampled)
    return sampled, stats, disallowed_counter


def unique_molecules_from_reactions(lines: Sequence[str]) -> List[str]:
    mol_set = set()
    for line in lines:
        rxn = line.split("|", 1)[0]
        reactants, products = rxn.split(">>", 1)
        for side in (reactants, products):
            for mol in side.split("."):
                mol = mol.strip()
                if mol:
                    mol_set.add(mol)
    return list(mol_set)


def remap_and_dedupe_molecules(molecules: Iterable[str]) -> Tuple[List[str], int]:
    remapped_set = set()
    parse_failed = 0
    for mol in molecules:
        remapped = remap_atom_map_from_one(mol)
        if remapped is None:
            parse_failed += 1
            continue
        remapped_set.add(remapped)
    return list(remapped_set), parse_failed


def filter_molecules_by_elements(
    molecules: Iterable[str],
    allowed: Set[str],
) -> Tuple[List[str], Counter, int]:
    kept: List[str] = []
    disallowed_counter: Counter = Counter()
    parse_failed = 0
    for mol in molecules:
        element_tuple = mol_symbol_tuple(mol)
        if element_tuple is None:
            parse_failed += 1
            continue
        elements = set(element_tuple)
        disallowed = elements - allowed
        if disallowed:
            disallowed_counter.update(disallowed)
            continue
        kept.append(mol)
    return kept, disallowed_counter, parse_failed


def sample_list(items: List[str], max_items: int, rng: random.Random) -> List[str]:
    if max_items <= 0 or len(items) <= max_items:
        rng.shuffle(items)
        return items
    return rng.sample(items, max_items)


def write_lines(path: Path, lines: Sequence[str]) -> None:
    with path.open("w") as f:
        for line in lines:
            f.write(f"{line}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("dataset/flower_new_dataset"),
        help="Directory containing train.txt/val.txt/test.txt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/flower_new_dataset_small_elem11"),
        help="Output directory for sampled reaction and pretrain files",
    )
    parser.add_argument(
        "--allowed-elements",
        type=str,
        default=",".join(DEFAULT_ALLOWED),
        help="Comma-separated allowed elements",
    )
    parser.add_argument("--max-train", type=int, default=50000)
    parser.add_argument("--max-val", type=int, default=5000)
    parser.add_argument("--max-test", type=int, default=10000)
    parser.add_argument("--max-pretrain-train", type=int, default=120000)
    parser.add_argument("--max-pretrain-val", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    allowed = parse_allowed_elements(args.allowed_elements)
    input_dir: Path = args.input_dir
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    split_max = {
        "train": args.max_train,
        "val": args.max_val,
        "test": args.max_test,
    }

    sampled_splits: Dict[str, List[str]] = {}
    split_stats: Dict[str, Dict[str, int]] = {}
    disallowed_stats: Dict[str, Counter] = {}

    for split in SPLITS:
        in_path = input_dir / f"{split}.txt"
        if not in_path.exists():
            raise FileNotFoundError(f"Missing input file: {in_path}")

        rng = random.Random(args.seed + SPLIT_SEED_OFFSET[split])
        sampled, stats, disallowed_counter = sample_reaction_split(
            path=in_path,
            allowed=allowed,
            max_lines=split_max[split],
            rng=rng,
        )
        sampled_splits[split] = sampled
        split_stats[split] = stats
        disallowed_stats[split] = disallowed_counter

    # Write sampled reaction splits.
    for split in SPLITS:
        write_lines(output_dir / f"{split}.txt", sampled_splits[split])

    # Build pretrain corpora from sampled train/val reaction splits only.
    pretrain_train_mols = unique_molecules_from_reactions(sampled_splits["train"])
    pretrain_val_mols = unique_molecules_from_reactions(sampled_splits["val"])
    pretrain_train_mols, pretrain_train_remap_failed = remap_and_dedupe_molecules(pretrain_train_mols)
    pretrain_val_mols, pretrain_val_remap_failed = remap_and_dedupe_molecules(pretrain_val_mols)

    pretrain_train_mols, pretrain_train_disallowed, pretrain_train_parse_failed = filter_molecules_by_elements(
        pretrain_train_mols, allowed
    )
    pretrain_val_mols, pretrain_val_disallowed, pretrain_val_parse_failed = filter_molecules_by_elements(
        pretrain_val_mols, allowed
    )

    pretrain_train_rng = random.Random(args.seed + 11)
    pretrain_val_rng = random.Random(args.seed + 12)
    pretrain_train_mols = sample_list(
        pretrain_train_mols, args.max_pretrain_train, pretrain_train_rng
    )
    pretrain_val_mols = sample_list(
        pretrain_val_mols, args.max_pretrain_val, pretrain_val_rng
    )

    # Plain molecule files
    write_lines(output_dir / "pretrain_train_mols.txt", pretrain_train_mols)
    write_lines(output_dir / "pretrain_val_mols.txt", pretrain_val_mols)

    # Reaction-like pretrain files that can be fed to existing train.py directly.
    pretrain_train_rxn = [f"{mol}>>{mol}|0" for mol in pretrain_train_mols]
    pretrain_val_rxn = [f"{mol}>>{mol}|0" for mol in pretrain_val_mols]
    write_lines(output_dir / "pretrain_train.txt", pretrain_train_rxn)
    write_lines(output_dir / "pretrain_val.txt", pretrain_val_rxn)

    metadata = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "seed": args.seed,
        "allowed_elements": sorted(allowed),
        "split_stats": split_stats,
        "split_top_disallowed_elements": {
            split: disallowed_stats[split].most_common(20) for split in SPLITS
        },
        "pretrain_stats": {
            "pretrain_train_mols": len(pretrain_train_mols),
            "pretrain_val_mols": len(pretrain_val_mols),
            "pretrain_train_reaction_lines": len(pretrain_train_rxn),
            "pretrain_val_reaction_lines": len(pretrain_val_rxn),
            "pretrain_train_remap_failed_mols": pretrain_train_remap_failed,
            "pretrain_val_remap_failed_mols": pretrain_val_remap_failed,
            "pretrain_train_rdkit_parse_failed_mols": pretrain_train_parse_failed,
            "pretrain_val_rdkit_parse_failed_mols": pretrain_val_parse_failed,
            "pretrain_train_top_disallowed_elements": pretrain_train_disallowed.most_common(20),
            "pretrain_val_top_disallowed_elements": pretrain_val_disallowed.most_common(20),
        },
    }

    with (output_dir / "metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
