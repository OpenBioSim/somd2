######################################################################
# SOMD2: GPU accelerated alchemical free-energy engine.
#
# Copyright: 2023-2026
#
# Authors: The OpenBioSim Team <team@openbiosim.org>
#
# SOMD2 is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# SOMD2 is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with SOMD2. If not, see <http://www.gnu.org/licenses/>.
#####################################################################

__all__ = ["ml_options", "prepare_ml_dynamics"]


def ml_options(config, mol_num):
    """
    Return the options needed to create an ML engine, which can be passed to
    worker processes, or None if no ML model is used.

    Parameters
    ----------

    config: :class: `Config <somd2.config.Config>`
        The simulation configuration.

    mol_num: sire.legacy.Mol.MolNum
        The number of the ML molecule.

    Returns
    -------

    ml: dict
        The ML options, or None.
    """
    if config.ml_model is None:
        return None

    return {
        "model": config.ml_model,
        "emle_model": config.ml_emle_model,
        "selection": config.ml_selection,
        "embedding": config.ml_embedding,
        "cutoff": config.ml_cutoff,
        "switch_width": config.ml_switch_width,
        "cuda_graph": config.ml_cuda_graph,
        "mol_num": mol_num.value(),
    }


def is_mace_model(name):
    """Whether the ML model is a MACE model, by name or as a model file."""
    return name.startswith("mace-off23") or name.endswith(".model")


def _create_model(name, device, emle_model=None):
    """
    Create a standard ML model by name, an EMLE model from a MACE model file,
    load a TorchScript EMLE model, or call a factory, 'module:function' or
    'file.py:function', on the given torch device.
    """
    import importlib
    import importlib.util
    import os

    import torch

    if name == "ani2x":
        from emle.models import ANI2xEMLE

        return ANI2xEMLE(emle_model=emle_model, device=device, dense_aev=True)

    if is_mace_model(name):
        from emle.models import MACEEMLE

        return MACEEMLE(mace_model=name, emle_model=emle_model, device=device)

    if os.path.isfile(name):
        model = torch.jit.load(name, map_location=device)
        if not hasattr(model, "_is_emle"):
            raise ValueError(
                f"'ml_model' isn't a TorchScript EMLE model: {name}. Scripted EMLE "
                "models need a version of emle-engine that keeps their '_is_emle' "
                "attribute. Use a factory for other models."
            )

        # TorchScript's fuser fails to compile the EMLE models on CUDA.
        torch._C._jit_set_texpr_fuser_enabled(False)

        return model

    target, _, function = name.rpartition(":")

    if target.endswith(".py"):
        spec = importlib.util.spec_from_file_location("_somd2_ml_model", target)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)

    return getattr(module, function)(device)


def prepare_ml_dynamics(system, dynamics_kwargs, ml):
    """
    Return the system and dynamics keyword arguments with an ML engine for the
    device in the keyword arguments, or both unchanged if 'ml' is None. The
    returned system has the MM intramolecular terms that the model replaces
    removed from the ML molecule. This is idempotent, so a system that was
    already returned, e.g. from a checkpoint, can be passed again.

    Parameters
    ----------

    system: :class: `System <sire.system.System>`
        The system.

    dynamics_kwargs: dict
        The dynamics keyword arguments, including the CUDA device index.

    ml: dict
        The ML options from 'ml_options', or None.

    Returns
    -------

    system: :class: `System <sire.system.System>`
        The system for the dynamics.

    dynamics_kwargs: dict
        The dynamics keyword arguments, including the ML engine.
    """
    if ml is None:
        return system, dynamics_kwargs

    import os

    import torch

    import sire as sr

    from ..config import Config

    model = _create_model(
        ml["model"],
        torch.device(f"cuda:{dynamics_kwargs['device']}"),
        ml["emle_model"],
    )
    ml_atoms = system[f"molnum {ml['mol_num']}"]
    if ml["selection"] is not None:
        ml_atoms = ml_atoms.atoms(ml["selection"])
    mechanical = ml["embedding"] == "mechanical"

    # Models other than those from a factory are EMLE models, which are
    # evaluated with the total charge of each end state.
    if ml["model"] in Config._choices["ml_model"] or os.path.isfile(ml["model"]):
        system, engine = sr.qm.emle(
            system,
            ml_atoms,
            model,
            cutoff=ml["cutoff"],
            switch_width=ml["switch_width"],
            gpu_resident=True,
            cuda_graph=ml["cuda_graph"],
            interpolate="end_states",
            mechanical_embedding=mechanical,
        )
    else:
        system, engine = sr.qm.create_engine(
            system,
            ml_atoms,
            model,
            mechanical_embedding=mechanical,
            gpu_resident=True,
            cuda_graph=ml["cuda_graph"],
            interpolate="end_states",
        )

    return system, {**dynamics_kwargs, "qm_engine": engine}
