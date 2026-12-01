import tempfile

import pytest

from somd2.config import Config
from somd2.runner import Runner

from tests.conftest import has_cuda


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
