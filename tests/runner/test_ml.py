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
    switch it to the lambda schedule.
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

        schedule = runner._config.lambda_schedule

        if ml_embedding == "electrostatic":
            assert schedule.get_stages() == ["embedding_off", "morph", "embedding_on"]
            assert schedule.has_molecule_schedule(0)
        else:
            assert schedule.get_stages() == ["morph"]
            assert not schedule.has_molecule_schedule(0)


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
