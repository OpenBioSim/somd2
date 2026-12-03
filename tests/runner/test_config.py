import tempfile

import sire as sr

import somd2

from somd2.config import Config
from somd2.runner import Runner


def test_dynamics_options():
    """Validate that dynamics options are set correctly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Load the demo stream file.
        mols = sr.load(sr.expand(sr.tutorial_url, "merged_molecule.s3"))

        # Create a config object.
        config = Config(platform="cpu", output_directory=tmpdir)

        # Instantiate a runner using the default config.
        # (All default options, other than platform="cpu".)
        runner = Runner(mols, config)

        # Initalise a fake simulation.
        d = runner._system.dynamics(**runner._dynamics_kwargs)

        # Timestep.
        assert str(config.timestep).lower() == str(d.timestep()).lower()

        # Schedule.
        assert (
            config.lambda_schedule.to_string().lower()
            == d.get_schedule().to_string().lower()
        )

        # Cutoff-type.
        assert config.cutoff_type.lower() == d.info().cutoff_type().lower()

        # Platform.
        assert config.platform.lower() == d.platform().lower()

        # Temperature and pressure.
        if not d.ensemble().is_micro_canonical():
            assert (
                str(config.temperature).lower()
                == str(d.ensemble().temperature()).lower()
            )
            assert str(config.pressure).lower() == str(d.ensemble().pressure()).lower()

        # Constraint.
        assert config.constraint.lower() == d.constraint().lower()

        # Perturbable_constraint.
        assert (
            config.perturbable_constraint.lower() == d.perturbable_constraint().lower()
        )

        # Integrator.
        assert config.integrator.lower().replace(
            "_", ""
        ) == d.integrator().__class__.__name__.lower().replace("integrator", "")


def test_logfile_creation():
    # Test that the logfile is only created once a runner is initialised, not
    # by the config alone - this is deferred so that a user can change
    # output_directory after constructing a Config (e.g. via the Python API)
    # without leaving behind a stale directory/duplicate log sink from the
    # default value.
    with tempfile.TemporaryDirectory() as tmpdir:
        # Load the demo stream file.
        mols = sr.load(sr.expand(sr.tutorial_url, "merged_molecule.s3"))
        from pathlib import Path

        # A config object alone should not create the logfile.
        config = Config(output_directory=tmpdir, log_file="test.log")
        assert config.log_file is not None
        assert not Path.exists(config.output_directory / config.log_file)

        # Test that a logfile is created once a runner object is initialised.
        runner = Runner(
            mols,
            Config(platform="cpu", output_directory=tmpdir, log_file="test1.log"),
        )
        assert runner._config.log_file is not None
        assert Path.exists(runner._config.output_directory / runner._config.log_file)

        somd2._logger.remove()


def test_morse_restraint_options():
    """Validate that the Morse restraint options are parsed correctly."""
    import math

    import pytest

    # The defaults are parsed as Sire units.
    config = Config()
    assert config.morse_hard_well_depth == sr.u("150 kcal mol-1")
    assert config.morse_soft_well_depth == sr.u("50 kcal mol-1")
    assert config.morse_soft_force_constant == sr.u("125 kcal mol-1 A-2")

    # Equivalent units are accepted, and converted.
    config = Config(morse_hard_well_depth="418.4 kJ mol-1")
    assert math.isclose(
        config.morse_hard_well_depth.to(sr.units.kcal_per_mol), 100.0, rel_tol=1e-6
    )

    # Well depths must be energies.
    for option in ("morse_hard_well_depth", "morse_soft_well_depth"):
        with pytest.raises(TypeError):
            Config(**{option: 150})

        with pytest.raises(ValueError, match="Unable to parse"):
            Config(**{option: "not a unit"})

        with pytest.raises(ValueError, match="units are invalid"):
            Config(**{option: "150 kcal mol-1 A-2"})

    # The force constant must be an energy per unit area.
    with pytest.raises(TypeError):
        Config(morse_soft_force_constant=125)

    with pytest.raises(ValueError, match="Unable to parse"):
        Config(morse_soft_force_constant="not a unit")

    with pytest.raises(ValueError, match="units are invalid"):
        Config(morse_soft_force_constant="125 kcal mol-1")


def test_ml_options():
    """Validate that the ML options are parsed correctly."""
    import math

    import pytest

    config = Config()
    assert config.ml_model is None
    assert config.ml_emle_model is None
    assert config.ml_selection is None
    assert config.ml_embedding == "mechanical"
    assert math.isclose(config.ml_cutoff.to(sr.units.angstrom), 7.5)
    assert config.ml_switch_width == 0.2
    assert config.ml_embedding_fraction == 0.1
    assert config.ml_cuda_graph is True

    config = Config(ml_model="ANI2x", ml_embedding="Electrostatic")
    assert config.ml_model == "ani2x"
    assert config.ml_embedding == "electrostatic"

    # Paths to a MACE model, a TorchScript model and an EMLE model are accepted.
    for suffix in (".model", ".pt"):
        with tempfile.NamedTemporaryFile(suffix=suffix) as f:
            assert Config(ml_model=f.name).ml_model == f.name

    with tempfile.NamedTemporaryFile(suffix=".mat") as f:
        assert Config(ml_emle_model=f.name).ml_emle_model == f.name

    with pytest.raises(ValueError, match="TorchScript"):
        Config(ml_model="not_a_model")

    with pytest.raises(ValueError, match="doesn't exist"):
        Config(ml_emle_model="missing_model.mat")

    # A factory in a file or an importable module is accepted.
    with tempfile.NamedTemporaryFile(suffix=".py") as f:
        assert Config(ml_model=f"{f.name}:create").ml_model == f"{f.name}:create"

        with pytest.raises(ValueError, match="factory"):
            Config(ml_model=f"{f.name}:")

    assert Config(ml_model="somd2:create").ml_model == "somd2:create"

    for ml_model in ("not_a_module_xyz:create", "missing_file.py:create"):
        with pytest.raises(ValueError, match="factory"):
            Config(ml_model=ml_model)

    assert Config(ml_selection="resnum 3").ml_selection == "resnum 3"
    assert Config(ml_selection="None").ml_selection is None

    with pytest.raises(TypeError):
        Config(ml_selection=3)

    with pytest.raises(ValueError, match="not recognised"):
        Config(ml_embedding="polarisable")

    with pytest.raises(ValueError, match="units are invalid"):
        Config(ml_cutoff="7.5 kcal mol-1")

    with pytest.raises(ValueError, match="between 0 and 1"):
        Config(ml_switch_width=1.5)

    with pytest.raises(TypeError):
        Config(ml_switch_width=True)

    for fraction in (0.0, 0.5):
        with pytest.raises(ValueError, match="between 0 and 0.5"):
            Config(ml_embedding_fraction=fraction)


def test_ml_unsupported_options(ethane_methanol):
    """Make sure that options that aren't supported with an ML model are rejected."""
    import pytest

    for options, match in (
        ({}, "CUDA platform"),
        ({"gcmc": True}, "GCMC"),
        ({"rest2_scale": 2.0}, "REST2"),
    ):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = Config(
                ml_model="ani2x", platform="cpu", output_directory=tmpdir, **options
            )

            with pytest.raises(ValueError, match=match):
                Runner(ethane_methanol, config)

    # The EMLE model is only used by ANI-2x and MACE models.
    with (
        tempfile.TemporaryDirectory() as tmpdir,
        tempfile.NamedTemporaryFile(suffix=".mat") as emle,
        tempfile.NamedTemporaryFile(suffix=".pt") as model,
    ):
        config = Config(
            ml_model=model.name,
            ml_emle_model=emle.name,
            platform="cpu",
            output_directory=tmpdir,
        )

        with pytest.raises(ValueError, match="'ml_emle_model' requires"):
            Runner(ethane_methanol, config)


def test_lambda_schedule_input_forms():
    """Validate that all supported lambda schedule input forms are accepted."""
    import os

    import pytest

    schedule = sr.cas.LambdaSchedule.standard_morph()

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "schedule.s3")
        sr.stream.save(schedule, path)

        # A named schedule, which is case insensitive.
        config = Config(lambda_schedule="DECOUPLE")
        assert config._lambda_schedule_name == "decouple"

        # The path to a stream file.
        config = Config(lambda_schedule=path)
        assert isinstance(config.lambda_schedule, sr.cas.LambdaSchedule)
        assert config._lambda_schedule_name is None

        # A hex string of the serialised object.
        config = Config(lambda_schedule=Config._to_hex(schedule))
        assert isinstance(config.lambda_schedule, sr.cas.LambdaSchedule)

        # The object itself.
        config = Config(lambda_schedule=schedule)
        assert isinstance(config.lambda_schedule, sr.cas.LambdaSchedule)

        # Anything else is rejected.
        with pytest.raises(ValueError, match="Unable to interpret"):
            Config(lambda_schedule="not_a_schedule")


def test_abfe_schedule_restraint_lever():
    """Validate that the ABFE schedules match the Boresch restraint lever."""
    import pytest

    split_levers = {"restraint_dihedral", "restraint_distance_angle"}

    # No restraint, so the lever used by the restraint search.
    config = Config(lambda_schedule="annihilate")
    assert split_levers.issubset(config.lambda_schedule.get_levers())

    combined = sr.mm.BoreschRestraints()
    combined.set_restraint_lever("combined")
    split = sr.mm.BoreschRestraints()
    split.set_restraint_lever("split")

    for name in ["annihilate", "decouple"]:
        config = Config(lambda_schedule=name, restraints=combined)
        levers = config.lambda_schedule.get_levers()
        assert "restraint" in levers
        assert split_levers.isdisjoint(levers)

        config = Config(lambda_schedule=name, restraints=split)
        assert split_levers.issubset(config.lambda_schedule.get_levers())

    with pytest.raises(ValueError, match="restraint_lever"):
        Config(
            lambda_schedule="annihilate", restraints=[combined, split]
        ).lambda_schedule

        # A stream file holding the wrong type of object.
        wrong_path = os.path.join(tmpdir, "wrong.s3")
        sr.stream.save(sr.cas.Symbol("x"), wrong_path)
        with pytest.raises(ValueError, match="not a 'LambdaSchedule'"):
            Config(lambda_schedule=wrong_path)


def test_auto_softcore_form():
    """
    Validate that the "auto" soft-core form follows the lambda schedule, even
    when the schedule is changed after the config is created, and that an
    explicit form is never overridden.
    """
    import pytest

    from somd2._utils._schedules import annihilate, decouple
    from somd2.runner._base import RunnerBase

    config = Config()
    assert config._softcore_form == "auto"
    assert config.softcore_form == "zacharias"

    config.lambda_schedule = "annihilate"
    assert config.softcore_form == "beutler"
    assert config.as_dict()["softcore_form"] == "beutler"
    assert config.lambda_schedule == annihilate(fix_epsilon=True)

    config.lambda_schedule = sr.cas.LambdaSchedule.standard_morph()
    assert config.softcore_form == "zacharias"

    config.lambda_schedule = "decouple"
    assert config.softcore_form == "beutler"

    config.softcore_form = "zacharias"
    assert config.softcore_form == "zacharias"
    assert config.lambda_schedule == decouple(fix_epsilon=False)

    config.lambda_schedule = "annihilate"
    assert config.softcore_form == "zacharias"

    # A run started with the old default can't silently switch form on restart.
    old = Config(lambda_schedule="annihilate", softcore_form="zacharias").as_dict()
    new = Config(lambda_schedule="annihilate").as_dict()
    with pytest.raises(ValueError, match="softcore_form='zacharias'"):
        RunnerBase._compare_configs(old, new)


def test_restraints_input_forms():
    """Validate that all supported restraint input forms are accepted."""
    import os

    import pytest

    mols = sr.load_test_files("ala.top", "ala.crd")
    restraint0 = sr.restraints.positional(mols, atoms="atomidx 0")
    restraint1 = sr.restraints.positional(mols, atoms="atomidx 1")

    with tempfile.TemporaryDirectory() as tmpdir:
        path0 = os.path.join(tmpdir, "restraint0.s3")
        both_path = os.path.join(tmpdir, "both.s3")
        sr.stream.save(restraint0, path0)
        sr.stream.save([restraint0, restraint1], both_path)

        # A single object, or a list of objects.
        assert len(Config(restraints=restraint0).restraints) == 1
        assert len(Config(restraints=[restraint0, restraint1]).restraints) == 2

        # The path to a stream file, or a list of paths.
        assert len(Config(restraints=path0).restraints) == 1
        assert len(Config(restraints=[path0, path0]).restraints) == 2

        # A stream file holding a list of sets of restraints.
        assert len(Config(restraints=both_path).restraints) == 2

        # A hex string of the serialised object.
        assert len(Config(restraints=Config._to_hex(restraint0)).restraints) == 1

        # Objects and paths can be mixed, and all are retained.
        config = Config(restraints=[restraint0, path0])
        assert len(config.restraints) == 2
        assert all(
            isinstance(restraint, sr.mm._MM.Restraints)
            for restraint in config.restraints
        )

        # Anything else is rejected.
        with pytest.raises(ValueError, match="Unable to interpret"):
            Config(restraints="not_a_restraint")

        # A stream file holding the wrong type of object.
        wrong_path = os.path.join(tmpdir, "wrong.s3")
        sr.stream.save(sr.cas.LambdaSchedule.standard_morph(), wrong_path)
        with pytest.raises(ValueError, match="must be a sire.mm._MM.Restraints"):
            Config(restraints=wrong_path)


def test_ghostly_kwargs():
    """Validate parsing, validation and serialisation of the ghostly options."""
    import pytest

    kwargs = {"k_soft": 3, "stiffen_rotamers": True}

    assert Config().ghostly_kwargs == {}
    assert Config(ghostly_kwargs=kwargs).ghostly_kwargs == kwargs

    # Key=value strings, as passed on the command line.
    parser = Config._create_parser()
    args = parser.parse_args(["--ghostly-kwargs", "k_soft=3", "stiffen_rotamers=true"])
    assert Config(ghostly_kwargs=args.ghostly_kwargs).ghostly_kwargs == kwargs

    # Unknown options and values of the wrong type are rejected.
    with pytest.raises(ValueError, match="not recognised"):
        Config(ghostly_kwargs={"k_sfot": 3})
    with pytest.raises(ValueError, match="not recognised"):
        Config(ghostly_kwargs={"system": None})
    with pytest.raises(ValueError, match="must be a bool"):
        Config(ghostly_kwargs={"stiffen_rotamers": 1})
    with pytest.raises(ValueError, match="must be a number"):
        Config(ghostly_kwargs={"k_soft": "soft"})
    with pytest.raises(ValueError, match="key=value"):
        Config(ghostly_kwargs=["k_soft"])

    # The options survive a round trip through the config dictionary.
    config = Config(ghostly_kwargs=kwargs)
    assert Config(**config.as_dict()) == config

    # A change in the options is detected on restart.
    Runner._compare_configs(
        config.as_dict(sire_compatible=True),
        Config(ghostly_kwargs=kwargs).as_dict(sire_compatible=True),
    )
    with pytest.raises(ValueError):
        Runner._compare_configs(
            config.as_dict(sire_compatible=True),
            Config(ghostly_kwargs={"k_soft": 4}).as_dict(sire_compatible=True),
        )


def test_ghostly_premodified():
    """Validate handling of systems that have already been modified by ghostly."""
    import pytest

    from ghostly import modify

    mols = sr.load(sr.expand(sr.tutorial_url, "merged_molecule.s3"))
    mols, _ = modify(mols)

    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(ValueError, match="already been modified"):
            Runner(mols, Config(platform="cpu", output_directory=tmpdir))

        Runner(
            mols,
            Config(platform="cpu", output_directory=tmpdir, ghost_modifications=False),
        )

        Runner(
            mols,
            Config(
                platform="cpu",
                output_directory=tmpdir,
                ghostly_kwargs={"force": True},
                overwrite=True,
            ),
        )


def test_equilibration_time(ethane_methanol):
    """Validate a single equilibration time, and one for each lambda window."""
    import pytest

    times = ["0ps", "1ps", "2ps"]

    # A single time, as passed on the command line.
    parser = Config._create_parser()
    args = parser.parse_args(["--equilibration-time", "1ps"])
    config = Config(equilibration_time=args.equilibration_time)
    assert config.equilibration_time == sr.u("1ps")
    assert Config(**config.as_dict()) == config

    # A time for each window.
    args = parser.parse_args(["--equilibration-time", *times])
    config = Config(equilibration_time=args.equilibration_time)
    assert config.equilibration_time == [sr.u(t) for t in times]
    assert Config(**config.as_dict()) == config

    with pytest.raises(ValueError, match="units are invalid"):
        Config(equilibration_time=["1ps", "1A"])
    with pytest.raises(TypeError):
        Config(equilibration_time=1)

    with tempfile.TemporaryDirectory() as tmpdir:
        config = {
            "platform": "cpu",
            "output_directory": tmpdir,
            "num_lambda": 3,
            "equilibration_time": times,
        }
        runner = Runner(ethane_methanol, Config(**config))
        assert runner._equilibration_times == [sr.u(t) for t in times]

        config["num_lambda"] = 4
        config["overwrite"] = True
        with pytest.raises(ValueError, match="Length of 'equilibration_time'"):
            Runner(ethane_methanol, Config(**config))


def test_help_text_scraping():
    """Validate that help text isn't truncated by the parameter name."""
    parser = Config._create_parser()

    for action in parser._actions:
        if action.dest == "restraints":
            break

    # The description wraps onto a line starting with the parameter name, which
    # must not be mistaken for the start of the next parameter.
    assert "applied to the atoms" in action.help
    assert "a list of sets" in action.help


def test_gcmc_runs_in_nvt():
    """
    Validate that GCMC simulations ignore the pressure, and that a GCMC run
    started with a pressure can't be restarted, whether the last config is
    read from a config file or from a checkpoint.
    """
    import pytest

    from somd2.runner._base import RunnerBase

    with tempfile.TemporaryDirectory() as tmpdir:
        for gcmc in (True, False):
            runner = RunnerBase.__new__(RunnerBase)
            runner._set_config(Config(output_directory=tmpdir, gcmc=gcmc))
            assert (runner._config.pressure is None) == gcmc

    old = Config(gcmc=True)
    new = Config(gcmc=True, pressure=None)

    # The config as stored in a checkpoint file.
    system = sr.system.System()
    system.set_property("config", old.as_dict(sire_compatible=True))
    checkpoint_config = dict(system.property("config"))

    for last_config, sire_compatible in (
        (old.as_dict(), False),
        (checkpoint_config, True),
    ):
        with pytest.raises(ValueError, match="run in the NVT ensemble"):
            RunnerBase._compare_configs(
                last_config, new.as_dict(sire_compatible=sire_compatible)
            )


def test_gcmc_region_options():
    """
    Validate the GCMC region options, and that runs without GCMC can be
    restarted although the defaults of these options have changed.
    """
    import pytest

    from somd2.runner._base import RunnerBase

    config = Config()
    assert config.gcmc_selection == "auto"
    assert config.gcmc_radius == "auto"
    assert config.gcmc_num_waters == "auto"
    assert config.gcmc_radius_padding == sr.u("5 A")

    config.gcmc_selection = "None"
    assert config.gcmc_selection is None
    config.gcmc_selection = "AUTO"
    assert config.gcmc_selection == "auto"
    config.gcmc_radius = "Auto"
    assert config.gcmc_radius == "auto"
    config.gcmc_num_waters = "12"
    assert config.gcmc_num_waters == 12

    for padding in ("-1 A", "0 A", "1 ps"):
        with pytest.raises(ValueError):
            config.gcmc_radius_padding = padding

    old = Config(gcmc_selection=None, gcmc_radius="4 A", gcmc_num_waters=20)
    RunnerBase._compare_configs(old.as_dict(), Config().as_dict())

    # The padding is reflected in the resolved radius, so it can change on restart.
    old = Config(gcmc=True, pressure=None, gcmc_radius="8 A", gcmc_radius_padding="3 A")
    new = Config(gcmc=True, pressure=None, gcmc_radius="8 A")
    RunnerBase._compare_configs(old.as_dict(), new.as_dict())

    old = Config(
        gcmc=True,
        pressure=None,
        gcmc_selection=None,
        gcmc_radius="4 A",
        gcmc_num_waters=20,
    )
    new = Config(gcmc=True, pressure=None, gcmc_radius="4 A", gcmc_num_waters=20)
    with pytest.raises(ValueError):
        RunnerBase._compare_configs(old.as_dict(), new.as_dict())


def test_rest2_region_options(ethane_methanol):
    """
    Validate the REST2 region options, and that the automatic region is
    resolved and recorded when REST2 is used, and left unset otherwise.
    """
    from pathlib import Path

    import pytest

    from somd2._utils._perturbed import perturbed_selection

    config = Config()
    assert config.rest2_selection == "auto"
    assert config.rest2_bonds == 2
    assert config.rest2_profile == "exponential"
    config.rest2_profile = "Linear"
    assert config.rest2_profile == "linear"
    with pytest.raises(ValueError):
        config.rest2_profile = "cubic"

    config.rest2_selection = "None"
    assert config.rest2_selection is None
    config.rest2_selection = "AUTO"
    assert config.rest2_selection == "auto"
    config.rest2_bonds = "3"
    assert config.rest2_bonds == 3

    for bonds in (-1, "two", 2.5, True):
        with pytest.raises(ValueError):
            config.rest2_bonds = bonds

    # A REST2 run started with the previous default region can't silently
    # switch to the automatic region on restart.
    from somd2.runner._base import RunnerBase

    old = Config(rest2_scale=2.0, rest2_selection=None).as_dict()
    new = Config(rest2_scale=2.0, rest2_selection="molidx 0 and atomidx 0").as_dict()
    with pytest.raises(ValueError, match="'rest2_selection' to None"):
        RunnerBase._compare_configs(old, new)

    for scale, expected in (
        (2.0, perturbed_selection(ethane_methanol, 2)),
        (1.0, None),
    ):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = Runner(
                ethane_methanol,
                Config(platform="cpu", output_directory=tmpdir, rest2_scale=scale),
            )
            assert runner._config.rest2_selection == expected

            written = Config.from_yaml(str(Path(tmpdir) / "config.yaml"))
            assert written.rest2_selection == expected

    somd2._logger.remove()


def test_rest2_profile_restart():
    """
    A REST2 run started before 'rest2_profile' existed can't silently switch to
    the exponential profile on restart, while runs without REST2 are unaffected.
    """
    import pytest

    from somd2.runner._base import RunnerBase

    def old_config(**kwargs):
        config = Config(**kwargs).as_dict()
        config.pop("rest2_profile")
        return config

    new = Config(rest2_scale=2.0).as_dict()
    with pytest.raises(ValueError, match="'rest2_profile' to 'linear'"):
        RunnerBase._compare_configs(old_config(rest2_scale=2.0), new)

    linear = Config(rest2_scale=2.0, rest2_profile="linear").as_dict()
    RunnerBase._compare_configs(old_config(rest2_scale=2.0), linear)
    RunnerBase._compare_configs(old_config(), Config().as_dict())
