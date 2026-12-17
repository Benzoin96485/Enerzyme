import os, pathlib, importlib, sys
from typing import Optional
from .models import get_model_str, build_model, get_pretrain_path
from .tasks.simulator import Simulation
from .utils import YamlHandler, logger
from .data.transform import Transform


class FFSimulate:
    def __init__(self, model_dir: str, config_path: str, out_dir: str, calculator_patch: Optional[str] = None, plumed_patch: Optional[str] = None, model_config_path: Optional[str] = None):
        self.model_dir = model_dir
        self.config = YamlHandler(config_path).read_yaml()
        self.out_dir = out_dir
        self.calculator_patch = calculator_patch
        self.plumed_patch = plumed_patch
        self.calculator_patch_module = None
        self.plumed_patch_module = None
        self.simulations = []
        pretrained = self.config.Simulation.get("pretrained")
        if pretrained:
            if calculator_patch or model_config_path:
                raise ValueError("Simulation.pretrained supplies the complete force field")
            if plumed_patch:
                self.plumed_patch_module = self._init_patch_module(plumed_patch)
            self.simulations.append(Simulation(
                config=self.config, model=None, model_path=None, out_dir=out_dir,
                transform=None, pretrained=pretrained, plumed_patch_module=self.plumed_patch_module,
            ))
            return
        model_config_path = os.path.join(self.model_dir, 'config.yaml') if model_config_path is None else model_config_path
        model_config = YamlHandler(model_config_path).read_yaml()
        logger.info('Model Config: {}'.format(model_config))
        self.transform = Transform(model_config.Datahub.transforms, simulation_mode=True)
        if self.calculator_patch is not None:
            self.calculator_patch_module = self._init_patch_module(self.calculator_patch)
            logger.info(f"Initialized calculator patch module: {self.calculator_patch}")
        if self.plumed_patch is not None:
            self.plumed_patch_module = self._init_patch_module(self.plumed_patch)
            logger.info(f"Initialized plumed patch module: {self.plumed_patch}")
        for FF_key, FF_params in model_config.Modelhub.internal_FFs.items():
            if FF_params.get("active", False):
                self._init_model(FF_key, FF_params)
        for FF_key, FF_params in model_config.Modelhub.external_FFs.items():
            if FF_params.get("active", False):
                self._init_model(FF_key, FF_params)

    def _init_patch_module(self, patch_path: str) -> None:
        p = pathlib.Path(patch_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(p)
        if p.suffix != ".py":
            raise ValueError(f"Plugin must be a .py file, got: {p}")

        # Hash the patch file to get a unique module name
        module_name = f"plugin_{p.stem}_{abs(hash(str(p)))}"
        spec = importlib.util.spec_from_file_location(module_name, str(p))
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot create module spec for {patch_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
    
    def _init_model(self, FF_key, FF_params):
        model_str = get_model_str(FF_key, FF_params)
        model = build_model(FF_params.architecture, FF_params.get("layers"), FF_params.get("build_params"))
        model_path = get_pretrain_path(os.path.join(self.model_dir, model_str), "best")
        self.simulations.append(Simulation(
            config=self.config,
            model=model,
            model_path=model_path,
            out_dir=self.out_dir,
            transform=self.transform,
            calculator_patch_module=self.calculator_patch_module,
            plumed_patch_module=self.plumed_patch_module
        ))
        self.simulations[-1].calculator.freeze_inference_weights()
        
    def run(self):
        for simulation in self.simulations:
            simulation.run()
