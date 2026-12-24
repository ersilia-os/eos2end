"""GSGE cyclic peptide permeability: descriptors, fragment graphs and the 12-network ensemble."""

import contextlib
import glob
import io
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import yaml
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from torch_geometric.data import Data
from torch_geometric.loader.dataloader import DataLoader

from GSGE import GSGE
from GSGE.graphs.compound_graph.data import preprocess_graph
from GSGE.utils_chem import standardize
from gsge_benchmark import descriptors as desc
from gsge_benchmark.models import init_model
from gsge_benchmark.models.ensemble import EnsembleModel

RDLogger.DisableLog("rdApp.*")

# The authors do not seed the 3D embedding, so their predictions change between runs.
SEED = 42
MAX_ATTEMPTS = 100000  # default of the authors' generate_conformer
MAX_WORKERS = 4
LOG_PAPP_MIN, LOG_PAPP_MAX = -8.0, -4.0


def _model_args(path):
    """Turn the flat training config ("gnn_args.gnn_encoder_name") into nested arguments."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    args = {}
    for key, entry in raw.items():
        parts = key.split(".")
        if parts[0] not in ("gnn_args", "desc_mlp_args", "fusion_mlp_args"):
            continue
        node = args
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = entry["value"]
    return args


def _describe(task):
    """Return the flat SMILES and its raw descriptors, or None if the molecule cannot be processed."""
    smiles, config = task
    try:
        flat = standardize(smiles) if smiles else None
        if not flat:
            return None
        # Same steps as gsge_benchmark.descriptors.generate_conformer, plus the seed.
        mol = Chem.AddHs(Chem.MolFromSmiles(flat))
        status = AllChem.EmbedMolecule(
            mol,
            maxAttempts=MAX_ATTEMPTS,
            useMacrocycleTorsions=True,
            randomSeed=SEED,
        )
        if status < 0:
            return None
        AllChem.UFFOptimizeMolecule(mol)
        mol = Chem.RemoveHs(mol)
        with contextlib.redirect_stderr(io.StringIO()):
            table = pd.concat(
                [
                    desc.calc_rdkit_descriptors([flat], descs=config["rdkit_desc"]),
                    desc.calc_mordred_2Ddescriptors(
                        [flat], descs=config["mordred_2d_desc"]
                    ),
                    desc.calc_mordred_3Ddescriptors(
                        [mol], descs=config["mordred_3d_desc"]
                    ),
                ],
                axis=1,
            )[config["order"]]
        values = pd.to_numeric(table.iloc[0], errors="coerce").to_numpy(dtype=float)
    except Exception:
        return None
    return (flat, values) if np.isfinite(values).all() else None


class PermeabilityPredictor:
    """Predict PAMPA log10 Papp (cm/s) of cyclic peptides from SMILES.

    Parameters
    ----------
    checkpoints_dir : str
        Folder with the 12 network weights, their configuration, the descriptor
        configuration and the fragment vocabulary.
    """

    def __init__(self, checkpoints_dir):
        with open(os.path.join(checkpoints_dir, "desc_config_inference.yaml")) as f:
            self.config = yaml.safe_load(f)
        order = self.config["order"]
        self.mean = np.array([self.config["desc_mean"][name] for name in order])
        self.std = np.array([self.config["desc_std"][name] for name in order])
        gsge = GSGE(GSGE_load_path=os.path.join(checkpoints_dir, "gsge_vocab.pkl"))
        self.grammar = gsge.vocab_manager.group_grammar
        weights = sorted(glob.glob(os.path.join(checkpoints_dir, "*.pth")))
        base = init_model(
            "GSGE_MM_model",
            _model_args(os.path.join(checkpoints_dir, "model_config.yaml")),
        )
        self.model = EnsembleModel(base, weights).eval()

    def _predict_one(self, flat, values):
        edge_index, node_features = preprocess_graph(flat, group_grammar=self.grammar)
        graph = Data(
            x=torch.tensor(node_features, dtype=torch.long).unsqueeze(1),
            edge_index=torch.tensor(edge_index, dtype=torch.long),
        )
        scaled = torch.tensor(
            ((values - self.mean) / self.std).astype(np.float32)
        )
        batch = next(iter(DataLoader([{"x": graph, "x1": scaled}], batch_size=1)))
        value = float(self.model(batch).item())
        return float(np.clip(value, LOG_PAPP_MIN, LOG_PAPP_MAX)) if np.isfinite(value) else None

    def predict(self, smiles_list):
        """Return one value per SMILES, in order; None where a molecule cannot be processed."""
        tasks = [(smiles, self.config) for smiles in smiles_list]
        workers = min(MAX_WORKERS, os.cpu_count() or 1, len(tasks))
        if workers > 1:
            with ProcessPoolExecutor(workers) as pool:
                described = list(pool.map(_describe, tasks))
        else:
            described = [_describe(task) for task in tasks]
        predictions = []
        for item in described:
            try:
                predictions.append(None if item is None else self._predict_one(*item))
            except Exception:
                predictions.append(None)
        return predictions
