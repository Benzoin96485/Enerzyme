from threading import Lock
from typing import Any, Dict, Optional

from addict import Dict as AddictDict
from ase import Atoms
from ase.calculators.calculator import Calculator
import numpy as np
import torch
from torch.nn import Module

from ..data.transform import Transform
from .calculator import ASECalculator
from .trainer import DTYPE_MAPPING, _load_state_dict


class Server:
    def __init__(
        self,
        config: AddictDict,
        model: Optional[Module] = None,
        model_path: Optional[str] = None,
        out_dir: Optional[str] = None,
        transform: Optional[Transform] = None,
        external_calculator: Optional[Calculator] = None,
        external_calculator_config: Optional[Dict[str, Any]] = None,
        internal_calculator_weight: float = 1.0,
        uncertainty_calculator_config: Optional[Dict[str, Any]] = None,
    ):
        self.neighbor_list_type = config.Server.get("neighbor_list", "full")
        self.cuda = config.Server.get("cuda", False)
        self.dtype = DTYPE_MAPPING[config.Server.get("dtype", "float64")]
        self.device = torch.device("cuda:0" if torch.cuda.is_available() and self.cuda else "cpu")
        self.out_dir = out_dir
        self.transform = transform
        self.internal_calculator_weight = internal_calculator_weight
        self.uncertainty_calculator_config = uncertainty_calculator_config
        self.external_calculator_config = external_calculator_config or dict()
        self.use_internal_calculator = (
            self.internal_calculator_weight != 0 or self.uncertainty_calculator_config is not None
        )

        if self.use_internal_calculator:
            if model is None or model_path is None:
                raise ValueError(
                    "Internal calculator requires a loaded model and model_path"
                )
            self.model = model.to(device=self.device, dtype=self.dtype)
            _load_state_dict(self.model, self.device, model_path, inference=True)
            self.model.eval()
        else:
            self.model = None

        self._calculator_lock = Lock()
        self.calculator = ASECalculator(
            model=self.model,
            device=self.device,
            dtype=self.dtype,
            transform=self.transform,
            neighbor_list_type=self.neighbor_list_type,
            neighbor_list_cutoff=config.Server.get("neighbor_list_cutoff"),
            neighbor_list_skin=config.Server.get("neighbor_list_skin", 0.0),
            use_fused_kernels=config.Server.get("fused_kernels", True),
            Hartree_in_E=config.Server.get("Hartree_in_E"),
            Bohr_in_R=config.Server.get("Bohr_in_R"),
            internal_calculator_weight=self.internal_calculator_weight,
            uncertainty_calculator_config=self.uncertainty_calculator_config,
            external_calculator=external_calculator,
            external_calculator_config=self.external_calculator_config,
        )

        self.Hartree_in_E = self.calculator.Hartree_in_E
        self.Bohr_in_R = self.calculator.Bohr_in_R

    def calculate(self, info):
        features = info.get("features", None)
        if features is None:
            return {}
        if features.get("N") is None:
            features["N"] = len(features["Ra"])

        atoms = Atoms(
            numbers=np.asarray(features["Za"]),
            positions=np.asarray(features["Ra"]),
            cell=features.get("cell"),
            pbc=features.get("pbc"),
        )
        if "hoh_o_mask" in features:
            atoms.new_array("hoh_o_mask", np.asarray(features["hoh_o_mask"]))
        atoms.info["charge"] = features.get("Q", 0)
        atoms.info["spin"] = features.get("S", 0) + 1

        # Concurrent requests share one ASE calculator and its trajectory caches.
        with self._calculator_lock:
            self.calculator.calculate(
                atoms,
                properties=["energy", "forces", "dipole", "charges", "polarizability"],
            )
            results = self.calculator.results.copy()

        output = {
            "E": [np.asarray(results["energy"]).reshape(()) / self.calculator.E_conversion_factor],
            "Fa": [np.asarray(results["forces"]) / self.calculator.F_conversion_factor],
        }
        if "dipole" in results:
            output["M2"] = [np.asarray(results["dipole"])]
        if "charges" in results:
            output["Qa"] = [np.asarray(results["charges"])]
        if "polarizability" in results:
            output["polarizability"] = [np.asarray(results["polarizability"])]
        return output
