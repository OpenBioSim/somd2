import pytest
import sire as sr

from somd2._viewer._data import Simulation
from somd2._viewer._summary import leg_settings_key, settings_key
from somd2.config import Config


def test_restraints_compared_by_value(tmp_path, ethane_methanol):
    """
    Make sure that runs with the same restraints have the same settings key,
    even though each serialisation of the restraints differs.
    """
    mols = ethane_methanol.clone()
    ligand = mols[0]

    def config(r0, use_pbc):
        restraint = sr.restraints.bond(
            mols, ligand[0], ligand[1], k="100 kcal mol-1 A-2", r0=r0, use_pbc=use_pbc
        )
        return {"restraints": [Config._to_hex(restraint)]}

    simulation = Simulation(tmp_path, "test")
    keys = [
        settings_key(simulation._comparable(config(r0, use_pbc)), set())
        for r0, use_pbc in (
            ("1.5 A", False),
            ("1.5 A", False),
            ("2.0 A", False),
            ("1.5 A", True),
        )
    ]

    assert keys[0] == keys[1]
    assert keys[0] != keys[2]
    assert keys[0] != keys[3]


def test_lambda_schedule_compared_by_value(tmp_path):
    """
    Make sure that runs with the same custom λ schedule have the same settings
    and leg settings keys, and that named schedules are left alone.
    """

    def config(scale):
        schedule = sr.cas.LambdaSchedule.standard_morph()
        schedule.set_equation(
            stage="morph", lever="charge", equation=scale * schedule.lam()
        )
        return {"lambda_schedule": Config._to_hex(schedule)}

    simulation = Simulation(tmp_path, "test")
    configs = [simulation._comparable(config(scale)) for scale in (0.5, 0.5, 0.8)]

    for key in (settings_key, leg_settings_key):
        keys = [key(c, set()) for c in configs]
        assert keys[0] == keys[1]
        assert keys[0] != keys[2]

    named = {"lambda_schedule": "standard_morph"}
    assert simulation._comparable(named) is named


def test_unreadable_values_compared_as_stored(tmp_path):
    """
    Make sure that restraints and schedules that can't be read are compared
    as stored, rather than failing.
    """
    config = {"restraints": ["not a restraint"], "lambda_schedule": "ab" * 32}
    assert Simulation(tmp_path, "test")._comparable(config) == config


@pytest.mark.parametrize(
    "names, name, parent, labels",
    [
        (["rep1/bound", "rep2/bound"], "rep{1,2}/bound", "", ["1", "2"]),
        (
            ["runs/edge_devel/somd2", "runs/edge_new/somd2"],
            "runs/edge_{devel,new}/somd2",
            "runs",
            ["devel", "new"],
        ),
        (["edge/bound_1", "edge/bound_2"], "edge/bound_{1,2}", "edge", ["1", "2"]),
        (["r/rep_1", "r/rep_12"], "r/rep_{1,12}", "r", ["1", "12"]),
        (["r/a1", "r/a2", "r/a10"], "r/a{1,2,10}", "r", ["1", "2", "10"]),
        (
            [f"r/a{i}" for i in range(1, 7)],
            "r/a{1,…,6}",
            "r",
            [str(i) for i in range(1, 7)],
        ),
        (["a/b", "a/b/c"], "a/{b,b/c}", "a", ["b", "b/c"]),
        (["same/path", "same/path"], "same/path", "same", ["path", "path"]),
    ],
)
def test_repeat_names(names, name, parent, labels):
    """
    Make sure that a set of repeats is named by the part that differs.
    """
    from somd2._viewer._summary import repeat_names

    assert repeat_names(names) == (name, parent, labels)


def test_label_repeats():
    """
    Make sure that only runs in a set of repeats are labelled.
    """
    from somd2._viewer._summary import label_repeats

    entries = [
        {"name": "runs/x_devel/somd2", "group": "g"},
        {"name": "runs/x_new/somd2", "group": "g"},
        {"name": "runs/y/somd2", "group": "h"},
        {"name": "runs/z/somd2"},
    ]
    label_repeats(entries)
    assert [e.get("group_label") for e in entries] == ["devel", "new", None, None]
    assert entries[0]["group_name"] == "runs/x_{devel,new}/somd2"
    assert entries[0]["group_parent"] == "runs"


@pytest.mark.parametrize(
    "names, name",
    [
        (["edge/bound", "edge/free"], "edge"),
        (["edge/bound/run", "edge/free/run"], "edge"),
        (["runs/x_water", "runs/x_vacuum"], "runs/x_{vacuum,water}"),
        (["runs/free_x", "runs/vacuum_x"], "runs/{free,vacuum}_x"),
        (["a/free", "b/vacuum"], "a/free + 1 more"),
        (["lig/free/rep{1,2,3}", "lig/vacuum/rep{1,2}"], "lig"),
        (["lig/rep{1,2}", "lig/rep{1,…,10}"], "lig"),
    ],
)
def test_common_name(names, name):
    """
    Make sure that legs are named by the part of their names that they share.
    """
    from somd2._viewer._summary import _common_name

    assert _common_name(names) == name


def _simulation(name, leg, perturbation, schedule, free_energy):
    return {
        "id": name,
        "name": name,
        "leg": leg,
        "perturbation": perturbation,
        "absolute": schedule in ("annihilate", "decouple"),
        "schedule": schedule,
        "cutoff_type": "pme",
        "vacuum_settings": ("settings", "settings"),
        "vacuum_values": {},
        "free_energy": free_energy,
        "free_energy_error": 0.1,
    }


def test_hydration():
    """
    Make sure that the free and vacuum legs of absolute and relative
    perturbations are paired with the right sign, and that free legs of
    binding free energies without a vacuum leg are left out, even if they
    aren't paired with a bound leg.
    """
    from somd2._viewer._summary import _hydration

    simulations = [
        _simulation("rel/free", "free", "a", "standard_morph", 3.0),
        _simulation("rel/vacuum", "vacuum", "a", "standard_morph", 5.0),
        _simulation("ann/free", "free", "b", "annihilate", 3.0),
        _simulation("ann/vacuum", "vacuum", "b", "annihilate", 5.0),
        _simulation("dec/free", "free", "c", "decouple", 3.0),
        _simulation("rbfe/bound", "bound", "d", "standard_morph", 1.0),
        _simulation("rbfe/free1", "free", "d", "standard_morph", 3.0),
        _simulation("rbfe/free2", "free", "d", "standard_morph", 3.0),
        _simulation("missing/free", "free", "e", "standard_morph", 3.0),
    ]

    results = {r["free"]: r for r in _hydration(simulations)}

    assert set(results) == {"rel/free", "ann/free", "dec/free", "missing/free"}
    assert results["missing/free"]["value"] is None
    assert (
        results["missing/free"]["note"] == "No vacuum leg found for this perturbation."
    )
    assert results["rel/free"]["quantity"] == "ΔΔG hyd"
    assert results["rel/free"]["value"] == pytest.approx(-2.0)
    assert results["ann/free"]["quantity"] == "ΔG hyd"
    assert results["ann/free"]["value"] == pytest.approx(2.0)
    assert results["dec/free"]["value"] == pytest.approx(-3.0)
    assert results["dec/free"]["vacuum"] is None


def test_vacuum_settings_ml_embedding():
    """
    Make sure that the free and vacuum legs of an ML calculation match when
    only the ML embedding settings differ, but not when the model does.
    """
    from somd2._viewer._summary import vacuum_settings

    free = {
        "ml_model": "ani2x",
        "ml_embedding": "electrostatic",
        "ml_cutoff": "7.5 A",
        "ml_switch_width": 0.2,
    }
    vacuum = {
        "ml_model": "ani2x",
        "ml_embedding": "mechanical",
        "ml_cutoff": "9 A",
        "ml_switch_width": 0.1,
    }

    assert vacuum_settings(free, set()) == vacuum_settings(vacuum, set())

    vacuum["ml_model"] = "mace-off23-small"
    assert vacuum_settings(free, set()) != vacuum_settings(vacuum, set())


def test_vacuum_settings_ml_selection():
    """
    Make sure that the ML embedding settings are compared when only part of the
    molecule is ML, since the rest of the molecule is MM in the vacuum leg.
    """
    from somd2._viewer._summary import vacuum_settings

    selection = "resnum 3 and not atomname N,H,C,O"
    free = {
        "ml_model": "ani2x",
        "ml_selection": selection,
        "ml_embedding": "electrostatic",
    }
    vacuum = {
        "ml_model": "ani2x",
        "ml_selection": selection,
        "ml_embedding": "mechanical",
    }

    assert vacuum_settings(free, set()) != vacuum_settings(vacuum, set())

    vacuum["ml_embedding"] = "electrostatic"
    assert vacuum_settings(free, set()) == vacuum_settings(vacuum, set())
