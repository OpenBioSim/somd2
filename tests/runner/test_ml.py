import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from somd2.config import Config
from somd2.io import parquet_to_dataframe
from somd2.runner import RepexRunner, Runner

# Not imported from tests.conftest, since mace-torch installs a 'tests' package
# that shadows it.
has_cuda = "CUDA_VISIBLE_DEVICES" in os.environ


@pytest.mark.skipif(not has_cuda, reason="CUDA not available.")
@pytest.mark.parametrize("ml_embedding", ["mechanical", "electrostatic"])
def test_ml_molecule(ethane_methanol, ml_embedding):
    """
    The ML molecule is found, and electrostatic embedding adds the stages that
    switch it to the lambda schedule of the dynamics, but not to the configured
    schedule, which is written to the config file.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        config = Config(
            platform="cuda",
            output_directory=tmpdir,
            ml_model="ani2x",
            ml_embedding=ml_embedding,
        )
        runner = Runner(ethane_methanol, config)

        assert runner._ml_mol_num == ethane_methanol[0].number()

        assert runner._config.lambda_schedule.get_stages() == ["morph"]

        schedule = runner._dynamics_kwargs["schedule"]

        if ml_embedding == "electrostatic":
            assert schedule.get_stages() == ["embedding_off", "morph", "embedding_on"]
            assert schedule.has_molecule_schedule(0)
        else:
            assert schedule.get_stages() == ["morph"]
            assert not schedule.has_molecule_schedule(0)


@pytest.mark.skipif(not has_cuda, reason="CUDA not available.")
def test_ml_custom_schedule_config(ethane_methanol):
    """
    A run started from the config file written by a run with electrostatic
    embedding and a custom schedule has the embedding stages only once.
    """
    from sire.cas import LambdaSchedule

    schedule = LambdaSchedule.standard_morph()
    schedule.add_charge_scale_stages()

    with tempfile.TemporaryDirectory() as tmpdir:
        config = Config(
            platform="cuda",
            output_directory=tmpdir,
            lambda_schedule=schedule,
            ml_model="ani2x",
            ml_embedding="electrostatic",
        )
        runner = Runner(ethane_methanol, config)
        stages = runner._dynamics_kwargs["schedule"].get_stages()

        config = Config.from_yaml(str(Path(tmpdir) / "config.yaml"))
        config.overwrite = True
        runner = Runner(ethane_methanol, config)

        assert runner._dynamics_kwargs["schedule"].get_stages() == stages


@pytest.mark.skipif(not has_cuda, reason="CUDA not available.")
@pytest.mark.parametrize("replica_exchange", [False, True])
@pytest.mark.parametrize("ml_embedding", ["mechanical", "electrostatic"])
def test_ml_run(ethane_methanol, replica_exchange, ml_embedding):
    """
    A short simulation with an ML model runs, and writes finite energies at
    every lambda value for each window.
    """
    pytest.importorskip("emle.models")

    with tempfile.TemporaryDirectory() as tmpdir:
        config = {
            "runtime": "12fs",
            "restart": False,
            "output_directory": tmpdir,
            "energy_frequency": "4fs",
            "checkpoint_frequency": "12fs",
            "frame_frequency": "12fs",
            "platform": "cuda",
            "num_lambda": 3,
            "replica_exchange": replica_exchange,
            "ml_model": "ani2x",
            "ml_embedding": ml_embedding,
        }

        runner_class = RepexRunner if replica_exchange else Runner
        runner = runner_class(ethane_methanol, Config(**config))
        runner.run()

        for lam in ["0.00000", "0.50000", "1.00000"]:
            energy_traj, _ = parquet_to_dataframe(
                Path(tmpdir) / f"energy_traj_{lam}.parquet"
            )
            assert len(energy_traj) > 0
            assert np.isfinite(energy_traj.to_numpy(dtype=float)).all()


# A factory for ANI-2x, which imports TorchANI's compiled extension in the
# process that creates the model.
_ANI2X_FACTORY = """
import torch


class ANI2x(torch.nn.Module):
    def __init__(self):
        super().__init__()
        import torchani

        self._model = torchani.models.ANI2x(periodic_table_index=True)

    def forward(self, numbers, charges_mm, xyz_qm, xyz_mm, cell=None):
        species = torch.where(numbers > 0, numbers, -1)
        energies = self._model((species, xyz_qm.float())).energies
        return 2625.499639479 * energies.double()


def create(device):
    return ANI2x().to(device)
"""


@pytest.mark.skipif(not has_cuda, reason="CUDA not available.")
def test_ml_factory(ethane_methanol):
    """A short simulation with a model from a factory runs and writes finite energies."""
    pytest.importorskip("torchani")

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "ani2x.py"
        path.write_text(_ANI2X_FACTORY)

        config = {
            "runtime": "12fs",
            "restart": False,
            "output_directory": Path(tmpdir) / "output",
            "energy_frequency": "4fs",
            "checkpoint_frequency": "12fs",
            "frame_frequency": "12fs",
            "platform": "cuda",
            "num_lambda": 2,
            "ml_model": f"{path}:create",
        }

        runner = Runner(ethane_methanol, Config(**config))
        runner.run()

        for lam in ["0.00000", "1.00000"]:
            energy_traj, _ = parquet_to_dataframe(
                Path(tmpdir) / "output" / f"energy_traj_{lam}.parquet"
            )
            assert len(energy_traj) > 0
            assert np.isfinite(energy_traj.to_numpy(dtype=float)).all()


@pytest.mark.skipif(not has_cuda, reason="CUDA not available.")
def test_ml_torchscript(ethane_methanol):
    """
    A self-contained TorchScript model is loaded for a window, which has a
    finite energy. A pair energy can't hold a molecule together, so it isn't run.
    """
    from typing import Optional

    import torch

    from somd2._utils._ml import prepare_ml_dynamics

    class PairModel(torch.nn.Module):
        def forward(
            self,
            numbers: torch.Tensor,
            charges_mm: torch.Tensor,
            xyz_qm: torch.Tensor,
            xyz_mm: torch.Tensor,
            cell: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            z = numbers.to(xyz_qm.dtype)
            d2 = ((xyz_qm.unsqueeze(-2) - xyz_qm.unsqueeze(-3)) ** 2).sum(dim=-1)
            return 1e-3 * (z.unsqueeze(-1) * z.unsqueeze(-2) * d2).sum(dim=(-2, -1))

    with tempfile.TemporaryDirectory() as tmpdir:
        path = str(Path(tmpdir) / "model.pt")
        torch.jit.save(torch.jit.script(PairModel()), path)

        config = Config(
            platform="cuda", output_directory=Path(tmpdir) / "output", ml_model=path
        )
        runner = Runner(ethane_methanol, config)

        kwargs = {**runner._dynamics_kwargs, "device": 0, "lambda_value": 0.5}
        system, kwargs = prepare_ml_dynamics(runner._system, kwargs, runner._ml)
        d = system.dynamics(**kwargs)

        names = [force.getName() for force in d.context().getSystem().getForces()]
        assert "QMForce" in names
        assert np.isfinite(d.current_potential_energy().value())
