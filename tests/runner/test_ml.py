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
        else:
            assert schedule.get_stages() == ["morph"]
        assert not schedule.has_molecule_schedule(0)


@pytest.mark.skipif(not has_cuda, reason="CUDA not available.")
def test_ml_electrostatic_alchemical_ion(ethane_methanol):
    """
    With electrostatic embedding, the charges of an alchemical ion and of the
    ML molecule are held at their end-state values in the embedding stages, so
    the ML model sees the MM charges of each end state.
    """
    import openmm

    from somd2._utils._ml import prepare_ml_dynamics

    with tempfile.TemporaryDirectory() as tmpdir:
        config = Config(
            platform="cuda",
            output_directory=tmpdir,
            ml_model="ani2x",
            ml_embedding="electrostatic",
            charge_difference=-1,
        )
        runner = Runner(ethane_methanol, config)

        kwargs = {**runner._dynamics_kwargs, "device": 0, "lambda_value": 0.0}
        system, kwargs = prepare_ml_dynamics(runner._system, kwargs, runner._ml)
        d = system.dynamics(**kwargs)

        perturbable = system.molecules()["perturbable"].molecules()
        assert len(perturbable) == 2

        # The atoms that are real and charged in both end states, whose charges
        # are in the NonbondedForce rather than the ghost forces.
        atoms = system.atoms()
        ml, ion = {}, {}
        for mol in perturbable:
            for atom in mol.atoms():
                q = (atom.property("charge0").value(), atom.property("charge1").value())
                real = all(atom.property(f"element{s}").num_protons() > 0 for s in "01")
                if real and q[0] != 0 and q[1] != 0:
                    target = ml if mol.number() == runner._ml_mol_num else ion
                    target[atoms.find(atom)] = q

        assert ml and any(q0 != q1 for q0, q1 in ion.values())

        context = d._d._omm_mols
        cljff = [
            f
            for f in context.getSystem().getForces()
            if isinstance(f, openmm.NonbondedForce)
        ][0]

        def charge(idx):
            q = cljff.getParticleParameters(idx)[0]
            return q.value_in_unit(openmm.unit.elementary_charge)

        # lambda and the end state of the charges
        expected = ((0.0, 0), (0.05, 0), (0.1, 0), (0.9, 1), (0.95, 1), (1.0, 1))

        for lam, state in expected:
            context.set_lambda(lam)
            for idx, q in {**ml, **ion}.items():
                assert charge(idx) == pytest.approx(q[state], abs=1e-6)


@pytest.mark.skipif(not has_cuda, reason="CUDA not available.")
def test_ml_selection(ethane_methanol):
    """
    'ml_selection' must be a valid selection for the ML molecule, a warning is logged if
    it leaves out perturbed atoms, and the selected atoms are passed to the engine.
    """
    from somd2 import _logger
    from somd2._utils._ml import prepare_ml_dynamics
    from somd2._utils._perturbed import perturbed_atoms

    mol = ethane_methanol.molecules("property is_perturbable")[0]

    def runner(selection, tmpdir):
        config = Config(
            platform="cuda",
            output_directory=tmpdir,
            ml_model="ani2x",
            ml_selection=selection,
            overwrite=True,
        )
        return Runner(ethane_methanol, config)

    with tempfile.TemporaryDirectory() as tmpdir:
        for selection in ("not a selection (", "atomname XYZ"):
            with pytest.raises(ValueError, match="Invalid 'ml_selection'"):
                runner(selection, tmpdir)

        # The runner reconfigures the logger, so check the selection again after.
        missing = perturbed_atoms(mol)[0]
        r = runner(f"not atomidx {missing}", tmpdir)
        messages = []
        handler = _logger.add(messages.append, level="WARNING")
        try:
            r._check_ml_selection(mol)
        finally:
            _logger.remove(handler)
        assert any("leaves out perturbed atoms" in str(m) for m in messages)

        r = runner("not atomname XYZ", tmpdir)
        kwargs = {**r._dynamics_kwargs, "device": 0}
        system, kwargs = prepare_ml_dynamics(r._system, kwargs, r._ml)
        start = system.atoms().find(system[f"molnum {r._ml['mol_num']}"].atoms()[0])
        assert list(kwargs["qm_engine"].get_atoms()) == list(
            range(start, start + mol.num_atoms())
        )


@pytest.mark.skipif(not has_cuda, reason="CUDA not available.")
@pytest.mark.parametrize("lambda_schedule", ["annihilate", "decouple"])
def test_ml_electrostatic_decoupled(ethane_methanol, lambda_schedule):
    """
    With electrostatic embedding, the embedding is only switched on at lambda = 0
    when the ML molecule is decoupled from its environment at lambda = 1.
    """
    import sire as sr

    mols = sr.morph.extract_perturbed(ethane_methanol)
    mol = sr.morph.decouple(mols[0], as_new_molecule=False)
    mols.update(mol)

    with tempfile.TemporaryDirectory() as tmpdir:
        config = Config(
            platform="cuda",
            output_directory=tmpdir,
            ml_model="ani2x",
            ml_embedding="electrostatic",
            lambda_schedule=lambda_schedule,
        )
        runner = Runner(mols, config)

        schedule = runner._ml_schedule
        assert schedule.get_stages() == ["embedding_off", "decharge", lambda_schedule]
        assert schedule.morph("qmff", "embed", 1.0, 1.0, 0.0) == pytest.approx(1.0)
        assert schedule.morph("qmff", "embed", 1.0, 1.0, 1.0) == pytest.approx(0.0)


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
def test_ml_run(phenethyl_mols, replica_exchange, ml_embedding):
    """
    A short simulation with an ML model runs, and writes finite energies at
    every lambda value for each window.
    """
    # TODO: Use the solvated ethane_methanol system once its ML minimisation,
    # which intermittently fails at lambda = 1, is fixed.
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
        runner = runner_class(phenethyl_mols, Config(**config))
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
    A TorchScript EMLE model gives the same energy as the standard model it was
    scripted from, and a TorchScript model that isn't an EMLE model is rejected.
    """
    from typing import Optional

    import torch

    pytest.importorskip("torchani")
    from emle.models import ANI2xEMLE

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

    scripted = torch.jit.script(ANI2xEMLE(dense_aev=True))
    if not hasattr(scripted, "_is_emle"):
        pytest.skip("emle-engine doesn't keep '_is_emle' when scripting models")

    def energy(ml_model, output):
        config = Config(
            platform="cuda",
            output_directory=output,
            ml_model=ml_model,
            ml_embedding="electrostatic",
        )
        runner = Runner(ethane_methanol, config)

        kwargs = {**runner._dynamics_kwargs, "device": 0, "lambda_value": 0.0}
        system, kwargs = prepare_ml_dynamics(runner._system, kwargs, runner._ml)
        return system.dynamics(**kwargs).current_potential_energy().value()

    with tempfile.TemporaryDirectory() as tmpdir:
        path = str(Path(tmpdir) / "model.pt")
        torch.jit.save(scripted, path)

        standard = energy("ani2x", Path(tmpdir) / "standard")
        assert energy(path, Path(tmpdir) / "scripted") == pytest.approx(
            standard, abs=0.05
        )

        torch.jit.save(torch.jit.script(PairModel()), path)

        with pytest.raises(ValueError, match="isn't a TorchScript EMLE model"):
            energy(path, Path(tmpdir) / "pair")


def test_ml_emle_model(monkeypatch):
    """The EMLE model is passed to the ANI-2x and MACE models."""
    emle_models = pytest.importorskip("emle.models")

    from somd2._utils._ml import _create_model

    class Model:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(emle_models, "ANI2xEMLE", Model)
    monkeypatch.setattr(emle_models, "MACEEMLE", Model)

    for name in ("ani2x", "mace-off23-small", "custom.model"):
        model = _create_model(name, "cpu", "model.mat")
        assert model.kwargs["emle_model"] == "model.mat"

    assert _create_model("custom.model", "cpu").kwargs["mace_model"] == "custom.model"
