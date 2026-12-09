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

__all__ = ["RunnerBase"]

from contextlib import contextmanager as _contextmanager
from glob import glob as _glob
from math import isclose as _isclose
from pathlib import Path as _Path
from shutil import copyfile as _copyfile

import sire as _sr
from sire.system import System as _System

from somd2 import _logger

from ..config import Config as _Config
from ..io import dataframe_to_parquet as _dataframe_to_parquet
from ..io import dict_to_yaml as _dict_to_yaml
from ..io import parquet_append as _parquet_append
from .._utils import _lam_sym
from .._utils._ml import is_mace_model as _is_mace_model


class RunnerBase:
    """
    Base class for the SOMD2 simulation runner.
    """

    # The number of threads available to Sire before any runner limited it.
    _total_sire_threads = None

    def __init__(self, system, config):
        """
        Constructor.

        Parameters
        ----------

        system: str, :class: `System <sire.system.System>`
            The perturbable system to be simulated. This can be either a path
            to a stream file, or a Sire system object.

        config: :class: `Config <somd2.config.Config>`
            The configuration options for the simulation.
        """
        self._load_system(system)
        self._set_config(config)
        self._log_system_size()
        self._check_inputs()

        # The system is fully prepared before the reference copy is stored and
        # the restart is checked, since the checkpoints must match it.
        pert_idxs, ion_indices = self._prepare_system()
        self._set_schedule(pert_idxs, ion_indices)
        self._apply_hmr()

        # Validate the samplers before anything is written to the output
        # directory.
        self._check_gcmc()
        self._set_terminal_groups()

        self._prepare_output_and_restart()
        self._finalise_systems()
        self._set_dynamics_kwargs()
        self._limit_sire_threads()
        self._set_tuned_pme_parameters()

    def _load_system(self, system):
        """
        Load the system to be simulated.

        Parameters
        ----------

        system: str, :class: `System <sire.system.System>`
            The perturbable system to be simulated. This can be either a path
            to a stream file, or a Sire system object.
        """
        if not isinstance(system, (str, _System)):
            msg = "'system' must be of type 'str' or 'sire.system.System'"
            _logger.error(msg)
            raise TypeError(msg)

        if isinstance(system, str):
            # Try to load the stream file.
            try:
                self._system = _sr.stream.load(system)
            except:
                msg = f"Unable to load system from stream file: '{system}'"
                _logger.error(msg)
                raise IOError(msg)
        else:
            self._system = system.clone()

    def _log_system_size(self):
        """
        Log the number of atoms and virtual sites in the input system.
        """
        try:
            num_virtual_sites = sum(
                mol.property("n_virtual_sites").as_integer()
                for mol in self._system.molecules("property n_virtual_sites")
            )
        except KeyError:
            num_virtual_sites = 0
        _logger.info(
            f"System contains {self._system.num_atoms()} atoms and "
            f"{num_virtual_sites} virtual sites."
        )

    def _set_config(self, config):
        """
        Validate the configuration and set up the output directory.

        Parameters
        ----------

        config: :class: `Config <somd2.config.Config>`
            The configuration options for the simulation.
        """
        if not isinstance(config, _Config):
            msg = "'config' must be of type 'somd2.config.Config'"
            _logger.error(msg)
            raise TypeError(msg)
        # Copy the config, since the runner modifies it, e.g. the lambda schedule.
        # Pickle it, as for worker processes, since Sire objects can't be deep copied.
        import pickle as _pickle

        self._config = _pickle.loads(_pickle.dumps(config))
        self._config._extra_args = {}

        # Create the output directory and configure the logger now that the
        # user's final choice of output directory is known.
        self._config._setup_output_directory()

        # GCMC of solvent water is only well defined at constant volume.
        if self._config.gcmc and self._config.pressure is not None:
            _logger.info(
                "GCMC simulations are run in the NVT ensemble, so the pressure is "
                "ignored."
            )
            self._config.pressure = None

        # Progress is reported through the logger, so silence Sire's progress
        # bars. This also lets Sire run dynamics in longer blocks, since the
        # blocks only exist to update the bar.
        _sr.base.ProgressBar.set_silent()

    @staticmethod
    def _box_vectors(space):
        """
        Return the box vector components of a periodic space, in Angstrom.
        """
        if hasattr(space, "vector0"):
            vectors = [space.vector0(), space.vector1(), space.vector2()]
        else:
            vectors = [space.dimensions()]
        return [x.value() for vector in vectors for x in vector]

    def _check_inputs(self):
        """
        Check the ML options, the perturbed system and the frame frequency, log
        the versions of the packages used, and set whether frames are saved.
        """
        if self._config.ml_model is not None:
            rest2_scale = self._config.rest2_scale
            if not isinstance(rest2_scale, list):
                rest2_scale = [rest2_scale]

            msg = None
            if self._config.gcmc:
                msg = "'ml_model' isn't supported with GCMC."
            elif any(scale != 1.0 for scale in rest2_scale):
                msg = "'ml_model' isn't supported with REST2."
            elif self._config.swap_end_states:
                msg = "'ml_model' isn't supported with 'swap_end_states'."
            elif self._config.ml_emle_model is not None and not (
                self._config.ml_model == "ani2x"
                or _is_mace_model(self._config.ml_model)
            ):
                msg = (
                    "'ml_emle_model' requires 'ml_model' to be 'ani2x' or a MACE model."
                )
            elif self._config.platform != "cuda":
                msg = "'ml_model' requires the CUDA platform."

            if msg is not None:
                _logger.error(msg)
                raise ValueError(msg)

        if self._config.replica_exchange and self._config.perturbed_system is not None:
            # Make sure the number of positions is correct.
            num_atoms = self._system.num_atoms()
            num_pert_atoms = self._config.perturbed_system.num_atoms()

            if num_atoms != num_pert_atoms:
                msg = (
                    f"Number of atoms in 'perturbed_system' ({num_pert_atoms}) does not match "
                    f"the number of atoms in the 'system' ({num_atoms})."
                )
                _logger.error(msg)
                raise ValueError(msg)

            # GCMC runs in the NVT ensemble, so every replica must share the same box.
            if self._config.gcmc:
                space = self._system.space()
                pert_space = self._config.perturbed_system.space()
                vectors = self._box_vectors(space)
                pert_vectors = self._box_vectors(pert_space)
                if space.what() != pert_space.what() or not all(
                    _isclose(a, b, rel_tol=1e-5, abs_tol=1e-5)
                    for a, b in zip(vectors, pert_vectors)
                ):
                    msg = (
                        f"The periodic box of 'perturbed_system' ({pert_space}) does not "
                        f"match that of the 'system' ({space}). GCMC runs in the NVT "
                        "ensemble, so both end states must share the same box. Rescale "
                        "the perturbed system to the reference box."
                    )
                    _logger.error(msg)
                    raise ValueError(msg)

        # Log the versions of somd2 and its OpenBioSim dependencies.
        from somd2 import get_versions as _get_versions

        versions = _get_versions()
        _logger.info(f"somd2 version: {versions['somd2']}")
        _logger.info(f"sire version: {versions['sire']}")
        _logger.info(f"biosimspace version: {versions['biosimspace']}")
        if self._config.ghost_modifications:
            _logger.info(f"ghostly version: {versions['ghostly']}")
        if self._config.gcmc:
            _logger.info(f"loch version: {versions['loch']}")

        # Flag whether frames are being saved.
        if (
            self._config.save_trajectories
            and self._config.frame_frequency > 0
            and self._config.frame_frequency <= self._config.runtime
        ):
            self._save_frames = True
        else:
            self._save_frames = False

        # Make sure the frame frequency doesn't exceed the checkpoint frequency.
        # This constraint is currently required to avoid issues with missing
        # frames when restarting from a checkpoint. This could be fixed by
        # temporarily adjusting the frame frequency for the first checkpoint
        # interval after a restart.
        if (
            self._save_frames
            and self._config.frame_frequency > self._config.checkpoint_frequency
        ):
            msg = (
                f"'frame_frequency' ({self._config.frame_frequency}) cannot be "
                f"greater than 'checkpoint_frequency' "
                f"({self._config.checkpoint_frequency}) when frames are saved, "
                f"i.e. when 'frame_frequency' <= 'runtime' ({self._config.runtime})."
            )
            _logger.error(msg)
            raise ValueError(msg)

    def _prepare_system(self):
        """
        Prepare the system for simulation: apply any perturbation file, check
        the perturbable molecules, set the simulation options that depend on
        the system, modify the bonded terms, and add alchemical ions.

        Returns
        -------

        pert_idxs: list of int
            The indices of the perturbable atoms.

        ion_indices: list of int
            The indices of the alchemical ions.
        """
        # Check whether we need to apply a perturbation to the reference system.
        if self._config.pert_file is not None:
            _logger.info(
                f"Applying perturbation to reference system: {self._config.pert_file}"
            )
            try:
                from .._utils._somd1 import apply_pert

                self._system = apply_pert(self._system, self._config.pert_file)
            except Exception as e:
                msg = f"Unable to apply perturbation to reference system: {e}"
                _logger.error(msg)
                raise IOError(msg)

            # Reconstruct end-state connectivity and intrascale matrices from
            # the bonded terms. The lambda=0 reference topology is used as the
            # starting point and the pertfile does not express changes in
            # connectivity or intrascale directly.
            from .._utils._somd1 import reconstruct_intrascale

            self._system = reconstruct_intrascale(self._system)

            # If we're not using SOMD1 compatibility, then reconstruct the original
            # perturbable system. We only need to do this if applying modifications
            # to ghost atom bonded terms.
            if (
                not self._config.somd1_compatibility
                and self._config.ghost_modifications
            ):
                from .._utils._somd1 import reconstruct_system

                self._system = reconstruct_system(self._system)

        # Make sure the system contains perturbable molecules.
        try:
            atoms = self._system["property is_perturbable"].atoms()
            pert_idxs = self._system.atoms().find(atoms)
        except KeyError:
            msg = "No perturbable molecules in the system"
            _logger.error(msg)
            raise KeyError(msg)

        # Link properties to the lambda = 0 end state.
        self._system = _sr.morph.link_to_reference(self._system)

        # Check to see if the end-state connectivities are the same.
        if not self._is_ring_break:
            for mol in self._system["property is_perturbable"].molecules():
                has_end_state_connectivity = False
                try:
                    # The molecule will have two connectivity properties if
                    # the merge detected a change in connectivity.
                    c0 = mol.property("connectivity0")
                    c1 = mol.property("connectivity1")
                    has_end_state_connectivity = True
                except:
                    # No connectivity change detected.
                    has_end_state_connectivity = False
                    pass

                # Check the connectivities regardless.
                if has_end_state_connectivity:
                    if c0 != c1:
                        msg = (
                            "End-state connectivities are different. If this is a ring-breaking "
                            "perturbation, please set 'lambda_schedule_name' to 'ring_break_morph' "
                            "(or 'reverse_ring_break_morph' for the reverse perturbation)."
                        )
                        _logger.warning(msg)
                        break

        # The ABFE schedules expect the ligand's bonded terms to be retained, which
        # sire.morph.annihilate() removes.
        if self._config._lambda_schedule_name in ("annihilate", "decouple"):
            for mol in self._system["property is_perturbable"].molecules():
                if (
                    mol.has_property("bond1")
                    and mol.property("bond0").num_functions() > 0
                    and mol.property("bond1").num_functions() == 0
                ):
                    msg = (
                        "The perturbable molecule has no bonds at lambda = 1, as "
                        "created by sire.morph.annihilate(). Create it with "
                        "sire.morph.decouple() instead. The lambda schedule alone "
                        "chooses between decoupling and annihilation."
                    )
                    _logger.error(msg)
                    raise ValueError(msg)

        # Check for a periodic space.
        self._has_space = self._check_space()

        # Check for water.
        try:
            # The search will fail if there are no water molecules.
            self._system["water"].molecules()
            self._has_water = True
        except:
            self._has_water = False

        # Check for protein (distinguishes ABFE from AHFE). A protein+ligand
        # system has more than one non-water molecule with at least 3 atoms;
        # a solvated ligand alone has only one.
        try:
            non_water_mols = self._system["(not water) and (atomidx > 1)"].molecules()
            self._has_protein = non_water_mols.num_molecules() > 1
        except:
            self._has_protein = False

        # Set by _generate_boresch_restraint() when a Boresch restraint is
        # auto-generated, then written into the energy trajectory parquet
        # metadata (see _checkpoint).
        self._standard_state_correction = None

        # Warn if dispersion correction is requested but can't be applied.
        if self._config.use_dispersion_correction and not self._has_water:
            msg = "Cannot use dispersion correction for vacuum simulations. Disabling!"
            _logger.warning(msg)
            self._config.use_dispersion_correction = False

        # Set the default configuration options.

        # Restrict the atomic properties used to define light atoms when
        # applying constraints.
        self._config._extra_args["check_for_h_by_max_mass"] = True
        self._config._extra_args["check_for_h_by_mass"] = False
        self._config._extra_args["check_for_h_by_element"] = False
        self._config._extra_args["check_for_h_by_ambertype"] = False

        # Make sure that perturbable LJ sigmas aren't scaled to zero.
        self._config._extra_args["fix_perturbable_zero_sigmas"] = (
            self._config.fix_perturbable_zero_sigmas
        )

        # Long-range dispersion correction.
        self._config._extra_args["use_dispersion_correction"] = (
            self._config.use_dispersion_correction
        )

        # PME parameters.
        self._config._extra_args["tolerance"] = self._config.pme_tolerance

        for option in ["pme_alpha", "pme_grid", "pme_spacing"]:
            value = getattr(self._config, option)
            if value is not None:
                self._config._extra_args[option] = value

        self._check_cupotential()

        # Auto-generate Morse restraints for ring-breaking perturbations with no
        # user-supplied Morse restraints. This is done before any modification of
        # the bonded terms, and before the reference system is stored and the
        # restart checks are performed, since the hard restraint replaces a bond
        # in the system, which must match the checkpoints.
        if self._is_ring_break and not self._has_restraints(
            _sr.mm.MorsePotentialRestraints
        ):
            try:
                self._config.restraints = (
                    self._config.restraints or []
                ) + self._generate_morse_restraints()
            except Exception as e:
                msg = (
                    "Unable to generate Morse restraints for ring-breaking "
                    f"perturbation: {e}. If the Morse potential has already been "
                    "applied to the input system, then pass the corresponding "
                    "restraints using the 'restraints' option."
                )
                _logger.error(msg)
                raise RuntimeError(msg)

        if self._config.ghostly_kwargs and (
            self._config.somd1_compatibility or not self._config.ghost_modifications
        ):
            _logger.warning(
                "'ghostly_kwargs' are ignored since ghost atom modifications aren't applied."
            )

        # We're running in SOMD1 compatibility mode.
        if self._config.somd1_compatibility:
            from .._utils._somd1 import make_compatible

            # First, try to make the perturbation SOMD1 compatible.

            _logger.info("Applying SOMD1 perturbation compatibility.")
            self._system = make_compatible(
                self._system,
                fix_perturbable_zero_sigmas=self._config.fix_perturbable_zero_sigmas,
            )
            self._system = _sr.morph.link_to_reference(self._system)

            # Ghost atoms are considered light when adding bond constraints.
            self._config._extra_args["ghosts_are_light"] = True

        # Apply modifications to bonded terms involving ghost atoms to avoid
        # spurious couplings to the physical system at the end states.
        elif self._config.ghost_modifications:
            from ghostly import modify

            kwargs = self._config.ghostly_kwargs

            try:
                modified = self._system.molecules("property ghostly_options")
            except KeyError:
                pass
            else:
                if not kwargs.get("force", False):
                    options = modified[0].property("ghostly_options")
                    msg = (
                        f"The system has already been modified by ghostly with options: {options}. "
                        "Set 'ghost_modifications=False' (--no-ghost-modifications) to use the "
                        "existing modifications, or pass 'force=True' in 'ghostly_kwargs' "
                        "(--ghostly-kwargs force=true) to apply new modifications on top of them."
                    )
                    _logger.error(msg)
                    raise ValueError(msg)

            _logger.info("Applying modifications to ghost atom bonded terms.")
            if kwargs:
                _logger.info(f"Using ghostly options: {kwargs}")
            try:
                self._system, self._modifications = modify(self._system, **kwargs)
            # Angle optimisation can sometimes fail.
            except Exception as e1:
                try:
                    self._system, self._modifications = modify(self._system, **kwargs)
                except Exception as e2:
                    msg = f"Unable to apply modifications to ghost atom bonded terms: {e1}; {e2}"
                    _logger.error(msg)
                    raise RuntimeError(msg)

        self._convert_water_to_amber()

        # Check the end state constraints.
        self._check_end_state_constraints()

        ion_indices = self._add_alchemical_ions()

        return pert_idxs, ion_indices

    def _convert_water_to_amber(self):
        """
        Convert the water topology to AMBER format if not already done. AMBER
        format adds an explicit H-H bond, giving fully rigid water (O-H and H-H
        constraints) rather than just O-H constraints under h_bonds.
        """
        try:
            waters = self._system["water"]
        except:
            waters = []

        if len(waters) > 0:
            from sire.legacy.IO import isAmberWater as _isAmberWater
            from sire.legacy.IO import setAmberWater as _setAmberWater

            if not _isAmberWater(waters[0]):
                num_atoms = waters[0].num_atoms()

                if num_atoms == 3:
                    model = "tip3p"
                elif num_atoms == 4:
                    try:
                        if (
                            waters[0].search("element Xx").atoms()[0].charge().value()
                            < -1.1
                        ):
                            model = "opc"
                        else:
                            model = "tip4p"
                    except:
                        model = "tip4p"
                elif num_atoms == 5:
                    model = "tip5p"
                try:
                    self._system = _System(_setAmberWater(self._system._system, model))
                    _logger.info(
                        f"Converting water topology to AMBER {model.upper()} format."
                    )
                except Exception as e:
                    _logger.error("Unable to convert water topology to AMBER format.")
                    raise e

    def _add_alchemical_ions(self):
        """
        Add alchemical ions to keep the charge constant when the end states
        have different charges.

        Returns
        -------

        ion_indices: list of int
            The indices of the alchemical ions.
        """
        # Get the charge difference between the two end states.
        charge_diff = self._get_charge_difference(self._system)

        # Make sure the difference is integer valued to 2 decimal places.
        if not round(charge_diff, 2).is_integer():
            _logger.warning("Charge difference between end states is not an integer.")
        charge_diff = round(charge_diff)

        # Make sure the charge difference matches the expected value
        # from the config.
        if (
            self._config.charge_difference is not None
            and self._config.charge_difference != charge_diff
        ):
            _logger.warning(
                f"The charge difference of {charge_diff} between the end states "
                f"does not match the specified value of {self._config.charge_difference}"
            )
            # The user value takes precedence.
            charge_diff = self._config.charge_difference
            _logger.info(
                f"Using user-specified value of {self._config.charge_difference}"
            )
        else:
            # Report that the charge will automatically be held constant.
            if charge_diff != 0 and self._config.charge_difference is None:
                _logger.info(
                    f"There is a charge difference of {charge_diff} between the end states. "
                    f"Adding alchemical ions to keep the charge constant."
                )

        # Create alchemical ions.
        ion_indices = []
        if charge_diff != 0:
            # On restart, reuse the exact molecule(s) chosen as alchemical ions
            # in the original run, rather than re-running the "furthest waters"
            # search. This makes ion selection independent of GCMC state (or
            # anything else that might change between runs), since the search
            # is otherwise only reproducible by assumption, not by construction.
            mol_indices = None
            if self._config.restart:
                mol_indices = self._load_alchemical_ion_indices()

            self._system, coalchemical_restraints, ion_indices, ion_mol_indices = (
                self._create_alchemical_ions(
                    self._system,
                    charge_diff,
                    restraint_distance=self._config.coalchemical_restraint_dist,
                    mol_indices=mol_indices,
                )
            )

            # Keep the stored indices in sync for any future restart.
            self._save_alchemical_ion_indices(ion_mol_indices)

            # Add the coalchemical restraints to the extra args.
            if coalchemical_restraints is not None:
                self._config._extra_args["coalchemical_restraints"] = (
                    coalchemical_restraints
                )

        return ion_indices

    def _apply_torsion_window(self):
        """
        Change torsions over part of each morph stage when an angle of a
        perturbable molecule becomes linear at one end state, according to
        the 'torsion_window' option.
        """
        mode = self._config.torsion_window
        self._config._torsion_windows = ""

        if mode == "false":
            return
        if self._config._lambda_schedule_name in ("annihilate", "decouple"):
            if mode == "true":
                _logger.warning(
                    "'torsion_window' is ignored for the "
                    f"'{self._config._lambda_schedule_name}' lambda schedule."
                )
            return

        from .._utils._linear_angles import find_linear_angles, torsion_window_bounds
        from .._utils._schedules import windowed_torsions

        schedule = self._config._lambda_schedule
        perturbable = self._system.molecules()["perturbable"].molecules()

        windows = {}
        for idx, mol in enumerate(perturbable):
            found = []
            for angle, state, bent_terms, linear_terms in find_linear_angles(mol):
                atoms = "-".join(str(i) for i in angle)
                if linear_terms:
                    _logger.warning(
                        f"A non-zero torsion or improper passes through angle {atoms} "
                        f"of perturbable molecule {idx} at {_lam_sym} = {state}, where "
                        "the angle is linear. The lambda schedule can't prevent its "
                        "force diverging."
                    )
                if bent_terms or mode == "true":
                    found.append((atoms, state))
            if not found:
                continue

            start, end = torsion_window_bounds({state for _, state in found})
            base = (
                schedule.get_molecule_schedule(idx)
                if schedule.has_molecule_schedule(idx)
                else schedule
            ).clone()
            for other in range(len(perturbable)):
                if base.has_molecule_schedule(other):
                    base.remove_molecule_schedule(other)

            try:
                mol_schedule = windowed_torsions(base, start, end)
            except ValueError as e:
                msg = f"Unable to apply 'torsion_window' to perturbable molecule {idx}: {e}"
                if mode == "true":
                    _logger.error(msg)
                    raise ValueError(msg)
                _logger.warning(msg)
                continue

            # Torsions that don't change need no window.
            if mol_schedule == base:
                continue

            windows[idx] = (mol_schedule, start, end, found)

        if not windows:
            if mode == "true":
                _logger.warning(
                    "'torsion_window' is enabled, but no torsions of a perturbable "
                    "molecule with an angle that becomes linear change, so the "
                    "lambda schedule is unchanged."
                )
            return

        for idx, (mol_schedule, start, end, found) in windows.items():
            schedule.set_molecule_schedule(idx, mol_schedule)
            angles = ", ".join(
                f"{atoms} ({_lam_sym} = {state})" for atoms, state in found
            )
            _logger.info(
                f"Angles of perturbable molecule {idx} become linear at one end "
                f"state (atom indices within the molecule): {angles}. Its torsions "
                f"and impropers will change over the fraction [{start}, {end}] of "
                "each stage in which they change."
            )
            if len({state for _, state in found}) > 1:
                _logger.warning(
                    f"Angles of perturbable molecule {idx} become linear at both end "
                    "states, so its torsions change over the middle of each stage. "
                    "This leaves them less margin before the angles are near "
                    "linear, so check this perturbation for instabilities."
                )

        self._config._torsion_windows = ";".join(
            f"{idx}:{start}-{end}" for idx, (_, start, end, _) in windows.items()
        )

    def _check_ml_selection(self, mol):
        """
        Make sure that 'ml_selection' selects atoms of the ML molecule, and warn
        if any of its perturbed atoms are left out, since they are treated with
        MM in both end states.

        Parameters
        ----------

        mol: sire.mol.Molecule
            The ML molecule.
        """
        from .._utils._perturbed import perturbed_atoms

        selection = self._config.ml_selection

        try:
            atoms = mol.atoms(selection)
        except Exception as e:
            msg = f"Invalid 'ml_selection' for the ML molecule: {selection}: {e}"
            _logger.error(msg)
            raise ValueError(msg)

        selected = {mol.atoms().find(atom) for atom in atoms}
        missing = sorted(set(perturbed_atoms(mol)) - selected)

        if missing:
            names = ", ".join(mol.atoms()[i].name().value() for i in missing)
            _logger.warning(
                f"'ml_selection' leaves out perturbed atoms of the ML molecule, which "
                f"are treated with MM in both end states: {names}"
            )

        _logger.info(
            f"Treating {len(atoms)} of the {mol.num_atoms()} atoms of the ML molecule "
            "with the ML model."
        )

    def _set_ml_molecule(self, ion_indices):
        """
        Find the perturbable molecule whose intramolecular energy comes from the
        ML model, i.e. the one that isn't an alchemical ion, and create the
        lambda schedule for the dynamics with the stages that switch its
        electrostatic embedding. The configured schedule is left unchanged, so
        that the stages aren't added again when a run is started from the
        config file it writes.

        Parameters
        ----------

        ion_indices: list of int
            The indices of the alchemical ions among the perturbable molecules.
        """
        self._ml_mol_num = None
        self._ml_schedule = None

        if self._config.ml_model is None:
            return

        perturbable = self._system.molecules()["perturbable"].molecules()
        candidates = [
            idx for idx in range(len(perturbable)) if idx not in (ion_indices or [])
        ]

        if len(candidates) != 1:
            msg = (
                "'ml_model' requires a single perturbable molecule, other than "
                f"alchemical ions. Found {len(candidates)}."
            )
            _logger.error(msg)
            raise ValueError(msg)

        ml_idx = candidates[0]
        self._ml_mol_num = perturbable[ml_idx].number()

        if self._config.ml_selection is not None:
            self._check_ml_selection(perturbable[ml_idx])

        if self._config.ml_embedding == "electrostatic":
            from .._utils._schedules import ml_embedding_stages

            decoupled = self._is_abfe_schedule
            self._ml_schedule = ml_embedding_stages(
                self._config._lambda_schedule,
                len(perturbable),
                self._config.ml_embedding_fraction,
                decoupled=decoupled,
            )
            if decoupled:
                _logger.info(
                    "Added a stage that switches the electrostatic embedding of the "
                    "ML molecule off at the start of the lambda schedule."
                )
            else:
                _logger.info(
                    "Added stages that switch the electrostatic embedding of the ML "
                    "molecule off and on at either end of the lambda schedule."
                )

    def _set_schedule(self, pert_idxs, ion_indices):
        """
        Set the soft-core form, the lambda schedule and values, and the REST2
        scaling factors.

        Parameters
        ----------

        pert_idxs: list of int
            The indices of the perturbable atoms.

        ion_indices: list of int
            The indices of the alchemical ions.
        """
        # Set the soft-core form.
        if self._config._softcore_form == "auto":
            schedule_name = self._config._lambda_schedule_name or "custom"
            msg = (
                f"Using the '{self._config.softcore_form}' soft-core form for the "
                f"'{schedule_name}' lambda schedule."
            )
            if schedule_name == "custom":
                msg += " Set softcore_form='beutler' for a custom ABFE schedule."
            _logger.info(msg)
        if self._config.softcore_form == "taylor":
            self._config._extra_args["use_taylor_softening"] = True
            self._config._extra_args["taylor_power"] = self._config.taylor_power
        elif self._config.softcore_form == "beutler":
            schedule_name = self._config._lambda_schedule_name
            if schedule_name not in (None, "annihilate", "decouple"):
                raise ValueError(
                    "The Beutler soft-core form is only supported with the 'annihilate' "
                    "or 'decouple' lambda schedules, or a custom schedule."
                )
            self._config._extra_args["use_beutler_softening"] = True
            self._config._extra_args["beutler_alpha"] = self._config.beutler_alpha

        # Build deferred schedules now that the softcore form is known.
        if self._config._lambda_schedule_name in ("annihilate", "decouple"):
            self._config._lambda_schedule = self._config._build_deferred_schedule()
            if self._is_abfe_bound:
                restraint_lever = self._config._boresch_restraint_lever() or "split"
                _logger.info(f"Using the '{restraint_lever}' Boresch restraint lever.")

        # Alchemical ions change their charge alongside the ligand so that the
        # system stays neutral. The morph schedules can be shared, but the ABFE
        # schedules' ghost-atom equations, e.g. fixed epsilon, are meant for the
        # ligand, so the ion gets its own schedule aligned with the decharge stage.
        if ion_indices:
            from sire.cas import LambdaSchedule as _LambdaSchedule

            schedule = self._config._lambda_schedule
            schedule_name = self._config._lambda_schedule_name
            is_abfe = self._is_abfe_schedule

            if is_abfe:
                from .._utils._schedules import (
                    abfe_alchemical_ion as _abfe_alchemical_ion,
                )

                ion_schedule = _abfe_alchemical_ion(schedule)
            elif schedule_name is None and schedule != _LambdaSchedule.standard_morph():
                _logger.warning(
                    "Alchemical ions use the 'standard_morph' lambda schedule with a "
                    "custom lambda schedule, so intermediate states will only be "
                    "neutral if the perturbable molecule's charge also changes "
                    "linearly with lambda."
                )
                ion_schedule = _LambdaSchedule.standard_morph()
            else:
                ion_schedule = None

            if ion_schedule is not None:
                for pert_idx in ion_indices:
                    schedule.set_molecule_schedule(pert_idx, ion_schedule)

        self._apply_torsion_window()
        self._set_ml_molecule(ion_indices)

        # Set the lambda values.
        if self._config.lambda_values:
            self._lambda_values = self._config.lambda_values
        elif self._config.num_lambda == 1:
            self._lambda_values = [0.0]
        else:
            self._lambda_values = [
                round(i / (self._config.num_lambda - 1), 5)
                for i in range(0, self._config.num_lambda)
            ]

        # Set the lambda energy list.
        if self._config.lambda_energy is not None:
            self._lambda_energy = self._config.lambda_energy
        else:
            self._lambda_energy = self._lambda_values

        # Make sure the lambda values are in the lambda energy list.
        is_missing = False
        for lambda_value in self._lambda_values:
            if lambda_value not in self._lambda_energy:
                self._lambda_energy.append(lambda_value)
                is_missing = True

        # Make sure the lambda_values entries are unique.
        if not len(self._lambda_values) == len(set(self._lambda_values)):
            msg = "Duplicate entries in 'lambda_values' list."
            _logger.error(msg)
            raise ValueError(msg)

        # Make sure the lambda_energy entries are unique.
        if not len(self._lambda_energy) == len(set(self._lambda_energy)):
            msg = "Duplicate entries in 'lambda_energy' list."
            _logger.error(msg)
            raise ValueError(msg)

        if self._config.chain_equilibration:
            if not self._config.replica_exchange:
                msg = "'chain_equilibration' requires 'replica_exchange'."
                _logger.error(msg)
                raise ValueError(msg)
            if isinstance(self._config.equilibration_time, list):
                msg = (
                    "'chain_equilibration' can't be used with a list of "
                    "'equilibration_time' values."
                )
                _logger.error(msg)
                raise ValueError(msg)

        # Set the equilibration time for each window.
        if isinstance(self._config.equilibration_time, list):
            if len(self._config.equilibration_time) != len(self._lambda_values):
                msg = (
                    "Length of 'equilibration_time' must match the number of "
                    f"{_lam_sym} values."
                )
                _logger.error(msg)
                raise ValueError(msg)
            self._equilibration_times = self._config.equilibration_time
        else:
            self._equilibration_times = [self._config.equilibration_time] * len(
                self._lambda_values
            )

        # Set the REST2 scale factors.
        is_rest2 = False
        if self._config.rest2_scale is not None:
            # Single value. Interpolate between 1.0 at the end states and rest2_scale
            # at lambda = 0.5.
            if isinstance(self._config.rest2_scale, float):
                from .._utils._schedules import rest2_scale_factors

                self._rest2_scale_factors = rest2_scale_factors(
                    self._config.rest2_scale,
                    self._lambda_energy,
                    self._config.rest2_profile,
                )
            else:
                if len(self._config.rest2_scale) != len(self._lambda_energy):
                    msg = f"Length of 'rest2_scale' must match the number of {_lam_sym} values."
                    if is_missing:
                        msg += (
                            " If you have omitted some 'lambda_values' from 'lambda_energy', "
                            "please add them to 'lambda_energy', along with the "
                            "corresponding 'rest2_scale' values."
                        )
                    _logger.error(msg)
                    raise ValueError(msg)
                # Make sure the end states are close to 1.0.
                if _isclose(self._lambda_energy[0], 0.0, abs_tol=1e-4):
                    if not _isclose(self._config.rest2_scale[0], 1.0, abs_tol=1e-4):
                        msg = f"'rest2_scale' must be 1.0 at {_lam_sym}=0."
                        _logger.error(msg)
                        raise ValueError(msg)
                if _isclose(self._lambda_energy[-1], 1.0, abs_tol=1e-4):
                    if not _isclose(self._config.rest2_scale[-1], 1.0, abs_tol=1e-4):
                        msg = f"'rest2_scale' must be 1.0 at {_lam_sym}=1."
                        _logger.error(msg)
                        raise ValueError(msg)
                self._rest2_scale_factors = self._config.rest2_scale
                if self._config.rest2_profile != "linear":
                    _logger.warning(
                        "'rest2_profile' is ignored, since 'rest2_scale' gives a "
                        f"scale factor for each {_lam_sym} window."
                    )

            # If there are any non-zero REST2 scale factors, then log it.
            if any(
                not _isclose(factor, 1.0, abs_tol=1e-4)
                for factor in self._rest2_scale_factors
            ):
                is_rest2 = True
                _logger.info(f"REST2 scaling factors: {self._rest2_scale_factors}")

        # Resolve the automatic REST2 region, which is only used with REST2.
        if self._config.rest2_selection == "auto":
            if is_rest2:
                from .._utils._perturbed import perturbed_selection

                try:
                    self._config.rest2_selection = perturbed_selection(
                        self._system, self._config.rest2_bonds, rings=True
                    )
                except Exception as e:
                    msg = (
                        f"Unable to select the perturbed atoms for the REST2 region: {e}. "
                        "Set 'rest2_selection' explicitly."
                    )
                    _logger.error(msg)
                    raise ValueError(msg) from e
                _logger.info(f"REST2 region: '{self._config.rest2_selection}'")
            else:
                self._config.rest2_selection = None

        # Make sure the REST2 selection is valid.
        if self._config.rest2_selection is not None:
            try:
                atoms = _sr.mol.selection_to_atoms(
                    self._system, self._config.rest2_selection
                )
            except:
                msg = "Invalid 'rest2_selection' value."
                _logger.error(msg)
                raise ValueError(msg)

            # Make sure the user hasn't selected all atoms.
            if len(atoms) == self._system.num_atoms():
                msg = "REST2 selection cannot contain all atoms in the system."
                _logger.error(msg)
                raise ValueError(msg)

            # Get the atom indices.
            idxs = self._system.atoms().find(atoms)

            # If no indices are in the perturbable region, then add them.
            if not any(i in pert_idxs for i in idxs):
                idxs = sorted(pert_idxs + idxs)
        else:
            idxs = pert_idxs

        # Log the atom indices in the REST2 selection.
        if is_rest2:
            _logger.info(f"REST2 selection contains {len(idxs)} atoms: {idxs}")

    def _apply_hmr(self):
        """
        Apply hydrogen mass repartitioning, if requested, accounting for any
        repartitioning already applied to the system.
        """

        if self._config.hmr:
            # Work out the current hydrogen mass factor.
            factor_non_water, factor_water = self._get_h_mass_factor(self._system)

            # If using SOMD1 compatibility, then adjust the default value.
            if self._config.somd1_compatibility and self._config.h_mass_factor == 3.0:
                self._config.h_mass_factor = 1.5
                _logger.info(
                    "Using hydrogen mass repartitioning factor of 1.5 for SOMD1 compatibility."
                )

            # We don't support repartiioning water molecules, so check those first.
            if factor_water is not None:
                if not _isclose(factor_water, 1.0, abs_tol=1e-4):
                    msg = (
                        "Water molecules have already been repartitioned with "
                        f"a factor of {factor_water:.3f}. We only support "
                        "repartitioning of non-water molecules."
                    )
                    _logger.error(msg)
                    raise ValueError(msg)

            # HMR has already been applied.
            if factor_non_water is not None:
                if not _isclose(factor_non_water, 1.0, abs_tol=1e-4):
                    _logger.info(
                        f"Detected existing hydrogen mass repartioning factor of {factor_non_water:.3f}"
                    )

                    if not _isclose(
                        factor_non_water, self._config.h_mass_factor, abs_tol=1e-4
                    ):
                        new_factor = self._config.h_mass_factor / factor_non_water
                        _logger.warning(
                            f"Existing hydrogen mass repartitioning factor of {factor_non_water:.3f} "
                            f"does not match the requested value of {self._config.h_mass_factor:.3f}. "
                            f"Applying new factor of {new_factor:.3f}."
                        )
                        self._system = self._repartition_h_mass(
                            self._system, new_factor
                        )

                else:
                    self._system = self._repartition_h_mass(
                        self._system, self._config.h_mass_factor
                    )

    def _prepare_output_and_restart(self):
        """
        Prepare the output files, store the reference system, and check for a
        valid restart.
        """
        # Flag whether this is a GPU simulation.
        self._is_gpu = self._config.platform in ["cuda", "opencl", "hip"]

        # Need to verify before doing any directory checks.
        if self._config.restart:
            self._verify_restart_config()

        # Check the output directories and create names of output files.
        self._filenames = self._prepare_output()

        # Per-window cache of the last saved energy-components time (ns),
        # used to skip duplicate rows on restart.
        self._last_ec_time = {}

        # Per-window energy-components rows collected since the last checkpoint,
        # and the number of rows at which they are written out regardless.
        self._ec_rows = {}
        self._max_ec_rows = 10000

        # Per-window GCMC ghost residue lines collected since the last checkpoint.
        self._ghost_rows = {}

        # Per-window cache of the integrator's integration force groups bitmask.
        self._integration_groups = {}

        # Store the current system as a reference.
        self._reference_system = self._system.clone()

        # Create a clone of the fully-prepared reference system with the
        # perturbed end-state coordinates and periodic space. This is done
        # after all system preparation so that the clone inherits the same
        # topology and properties. It is used to seed starting coordinates for
        # the replicas closest to the perturbed end state, i.e. lambda > 0.5,
        # or lambda < 0.5 when the end states are swapped.
        if self._config.replica_exchange and self._config.perturbed_system is not None:
            from sire.legacy.IO import setCoordinates as _setCoordinates

            pert_coords = _sr.io.get_coords_array(
                _sr.morph.link_to_perturbed(self._config.perturbed_system)
            )
            self._perturbed_system = _sr.system.System(
                _setCoordinates(self._system._system, pert_coords.tolist())
            )
            self._perturbed_system.set_space(self._config.perturbed_system.space())

            # Link properties to the lambda = 0 end state.
            self._perturbed_system = _sr.morph.link_to_reference(self._perturbed_system)
        else:
            self._perturbed_system = None

        # Check for a valid restart.
        if self._config.restart:
            if self._config.use_backup:
                self._restore_backup_files()
            self._is_restart, self._system = self._check_restart()
        else:
            self._is_restart = False
            self._cleanup()

        if self._config.replica_exchange and self._config.perturbed_system is not None:
            # Check whether the perturbed system was loaded from file. If not
            # we need to save to the output directory and update the config to
            # point to the new file.
            if self._config._perturbed_system_file is None:
                filename = str(
                    _Path(self._config.output_directory) / "perturbed_system.s3"
                )
                _sr.stream.save(self._config.perturbed_system, filename)
                self._config._perturbed_system_file = filename
                _logger.info(f"Saving perturbed system to {filename}")

        # Write YAML configuration file to the output directory.
        if self._config.write_config:
            _dict_to_yaml(
                self._config.as_dict(),
                self._filenames[0]["config"],
            )

        # Append only this number of lines from the end of the dataframe during checkpointing.
        self._energy_per_block = int(
            self._config.checkpoint_frequency / self._config.energy_frequency
        )

    def _set_gcmc_region(self):
        """
        Validate the GCMC selection and resolve the 'auto' GCMC options: the
        selection of perturbed atoms, a radius that covers the selection, and
        enough ghost waters to fill the free volume of the GCMC sphere. These
        are resolved from the input system, so a restart resolves them to the
        same values.
        """
        from .._utils._gcmc import (
            bulk_ghost_waters,
            ghost_waters,
            selection_geometry,
            selection_sites,
        )
        from .._utils._perturbed import perturbed_selection

        is_auto = self._config.gcmc_selection == "auto"
        if is_auto:
            try:
                self._config.gcmc_selection = perturbed_selection(self._system)
            except Exception as e:
                msg = (
                    f"Unable to select the perturbed atoms for the GCMC sphere: {e}. "
                    "Set 'gcmc_selection' explicitly."
                )
                _logger.error(msg)
                raise ValueError(msg)

        selection = self._config.gcmc_selection

        # The radius isn't used when sampling the entire simulation box.
        if selection is None:
            if self._config.gcmc_num_waters == "auto":
                self._config.gcmc_num_waters = bulk_ghost_waters(self._system)
            _logger.info(
                "GCMC moves will be attempted within the entire simulation box "
                f"with {self._config.gcmc_num_waters} ghost waters."
            )
            return

        try:
            _sr.mol.selection_to_atoms(self._system, selection)
        except Exception:
            msg = "Invalid 'gcmc_selection' value."
            _logger.error(msg)
            raise ValueError(msg)

        try:
            centre, extent = selection_geometry(self._system, selection)

            if isinstance(self._config.gcmc_radius, str):
                radius = extent + self._config.gcmc_radius_padding.to("A")
                self._config.gcmc_radius = f"{radius:.3f} A"

            if self._config.gcmc_num_waters == "auto":
                num_waters = ghost_waters(
                    self._system,
                    centre,
                    self._config.gcmc_radius.to("A"),
                    self._config.gcmc_standard_volume.value(),
                )
                # Bulk moves draw on the same ghost waters.
                if self._config.gcmc_bulk_sampling_probability > 0:
                    num_waters += bulk_ghost_waters(self._system)
                self._config.gcmc_num_waters = num_waters
            sites = selection_sites(self._system, selection) if is_auto else []
        except Exception as e:
            msg = f"Unable to set up the GCMC sphere for '{selection}': {e}"
            _logger.error(msg)
            raise ValueError(msg)

        if len(sites) > 1:
            import itertools as _itertools

            import numpy as _np

            separation = max(
                _np.linalg.norm(a - b) for a, b in _itertools.combinations(sites, 2)
            )
            _logger.warning(
                f"The perturbed atoms form {len(sites)} separate sites, up to "
                f"{separation:.1f} Å apart, so the GCMC sphere covers all of them "
                f"with a radius of {self._config.gcmc_radius}. Set 'gcmc_selection' "
                "to restrict it to one site."
            )

        _logger.info(
            f"GCMC sphere of radius {self._config.gcmc_radius} centred on "
            f"'{selection}', with {self._config.gcmc_num_waters} ghost waters."
        )

    def _check_cupotential(self):
        """
        Validate the cuPotential options and pass them to Sire.
        """

        self._use_cupotential = False

        if not self._config.cupotential:
            return

        if not self._has_space:
            _logger.warning(
                "cuPotential requires a periodic space, so it won't be used for "
                "this simulation."
            )
            return

        msg = None
        if self._config.platform != "cuda":
            msg = "cuPotential requires the CUDA platform."
        elif self._config.cutoff_type != "pme":
            msg = "cuPotential requires 'cutoff_type' to be 'pme'."
        elif self._config.precision == "double":
            msg = "cuPotential doesn't support double precision."
        elif any(
            getattr(self._config, option) is not None
            for option in ["pme_alpha", "pme_grid", "pme_spacing"]
        ):
            msg = (
                "cuPotential chooses its own PME parameters, so 'pme_alpha', "
                "'pme_grid' and 'pme_spacing' can't be set."
            )
        if msg is not None:
            _logger.error(msg)
            raise ValueError(msg)

        tolerance = 5e-4
        if self._config.pme_tolerance != tolerance:
            _logger.warning(
                f"cuPotential uses a fixed PME tolerance of {tolerance}, so the "
                f"'pme_tolerance' of {self._config.pme_tolerance} will be ignored."
            )

        self._config._extra_args["tolerance"] = tolerance
        self._config._extra_args["use_cupotential"] = True
        self._use_cupotential = True

        if self._config.integrator == "langevin_middle":
            _logger.info("Using cuPotential, including its integrator and barostat.")
        else:
            _logger.warning(
                "The cuPotential integrator only supports 'langevin_middle', so "
                f"the standard '{self._config.integrator}' integrator will be used."
            )

    def _check_gcmc(self):
        """
        Validate the GCMC options, if GCMC is used.
        """

        if self._config.gcmc:
            if self._config.platform not in ["cuda", "opencl"]:
                msg = "GCMC simulations require the CUDA or OpenCL platform."
                _logger.error(msg)
                raise ValueError(msg)

            if not self._has_space:
                msg = "GCMC simulations require a periodic space."
                _logger.error(msg)
                raise ValueError(msg)

            # Check that the system is solvated with water molecules. This
            # is required for GCMC simulations since the existing waters
            # provide a template for the ghost waters.
            try:
                self._system["water"].molecules()[0]
            except:
                msg = "No water molecules in the system. Cannot perform GCMC."
                _logger.error(msg)
                raise ValueError(msg)

            # Make sure the GCMC frequency is a multiple of the energy frequency.
            if self._config.gcmc_frequency is None:
                self._config.gcmc_frequency = str(self._config.energy_frequency)
                msg = (
                    f"'gcmc_frequency' not specified. Setting to 'energy_frequency' of "
                    f"{self._config.energy_frequency}."
                )
                _logger.info(msg)
            else:
                # Get the ratio.
                ratio = (
                    self._config.gcmc_frequency / self._config.energy_frequency
                ).value()

                # Make sure it's an integer.
                if not _isclose(ratio, round(ratio), abs_tol=1e-4):
                    msg = "'gcmc_frequency' must be a multiple of 'energy_frequency'."
                    _logger.error(msg)
                    raise ValueError(msg)

            # Get the ratio.
            ratio = (
                self._config.frame_frequency / self._config.energy_frequency
            ).value()

            # Make sure it's an integer.
            if not _isclose(ratio, round(ratio), abs_tol=1e-4):
                msg = "'frame_frequency' must be a multiple of 'energy_frequency'."
                _logger.error(msg)
                raise ValueError(msg)

            # Ghost waters are written by GCMC moves, so frames must coincide
            # with them.
            ratio = (self._config.frame_frequency / self._config.gcmc_frequency).value()

            if not _isclose(ratio, round(ratio), abs_tol=1e-4):
                msg = "'frame_frequency' must be a multiple of 'gcmc_frequency'."
                _logger.error(msg)
                raise ValueError(msg)

            # Make sure the checkpoint frequency is a multiple of the frame frequency.

            # Get the ratio.
            ratio = (
                self._config.checkpoint_frequency / self._config.frame_frequency
            ).value()

            # Make sure it's an integer.
            if not _isclose(ratio, round(ratio), abs_tol=1e-4):
                msg = "'checkpoint_frequency' must be a multiple of 'frame_frequency'."
                _logger.error(msg)
                raise ValueError(msg)

            # Make sure the runtime is a multiple of the frame frequency.

            # Get the ratio.
            ratio = (self._config.runtime / self._config.frame_frequency).value()

            # Make sure it's an integer.
            if not _isclose(ratio, round(ratio), abs_tol=1e-4):
                msg = "'runtime' must be a multiple of 'frame_frequency'."
                _logger.error(msg)
                raise ValueError(msg)

            # Store the excess chemcical potential value.
            self._mu_ex = self._config.gcmc_excess_chemical_potential.value()

            self._set_gcmc_region()

            # GCMC LRC map options.
            if self._config.use_dispersion_correction:
                self._config._extra_args["use_gcmc_lrc"] = True
                self._config._extra_args["num_gcmc_waters"] = (
                    self._config.gcmc_num_waters
                )

    def _set_terminal_groups(self):
        """
        Validate the terminal flip options and detect the terminal ring groups,
        if terminal flips are used.
        """
        if self._config.terminal_flip_frequency is not None:
            # Make sure the terminal flip frequency is a multiple of the
            # energy frequency.
            ratio = (
                self._config.terminal_flip_frequency / self._config.energy_frequency
            ).value()

            if not _isclose(ratio, round(ratio), abs_tol=1e-4):
                msg = "'terminal_flip_frequency' must be a multiple of 'energy_frequency'."
                _logger.error(msg)
                raise ValueError(msg)

            # Auto-detect terminal ring groups using Sire connectivity.
            from ._samplers import detect_terminal_groups

            flip_angle = (
                self._config.terminal_flip_angle.to("degrees").value()
                if self._config.terminal_flip_angle is not None
                else None
            )
            self._terminal_groups = detect_terminal_groups(
                self._system,
                flip_angle=flip_angle,
                max_mobile_atoms=self._config.terminal_flip_max_mobile_atoms,
            )

            if not self._terminal_groups:
                _logger.warning(
                    "No terminal ring groups detected. Terminal flip moves will not "
                    "be performed."
                )
            else:
                _logger.info(
                    f"Detected {len(self._terminal_groups)} terminal ring group(s) "
                    f"for terminal flip MC."
                )
                for i, (angle, indices) in enumerate(self._terminal_groups):
                    _logger.info(
                        f"  Group {i}: flip angle = {angle}°, "
                        f"anchor = {indices[0]}, pivot = {indices[1]}, "
                        f"{len(indices) - 2} mobile atom(s)"
                    )
        else:
            self._terminal_groups = []

    def _finalise_systems(self):
        """
        Store the initial time of each system, fill in any missing systems,
        and write the end-state topologies.
        """
        # Store the initial system time. Windows whose checkpoint couldn't be
        # loaded start again from the reference system.
        if isinstance(self._system, list):
            for i, system in enumerate(self._system):
                if system is None:
                    self._system[i] = self._reference_system.clone()
            self._initial_time = [system.time() for system in self._system]
        else:
            self._initial_time = [self._system.time()] * len(self._lambda_values)

        # Create the lock file name.
        self._lock_file = str(self._config.output_directory / "somd2.lock")

        # Write the end-state topologies. A GCMC restart keeps those already
        # written, since they include the additional waters.
        if isinstance(self._system, list):
            mols = self._system[0]
        else:
            mols = self._system
        topologies = (self._filenames["topology0"], self._filenames["topology1"])
        if not (
            self._config.restart
            and self._config.gcmc
            and all(_Path(t).exists() for t in topologies)
        ):
            _sr.save(_sr.morph.link_to_reference(mols), topologies[0])
            _sr.save(_sr.morph.link_to_perturbed(mols), topologies[1])
        self._gcmc_topology_saved = False

        # Saved with checkpoints for the viewer, so a failure is only a warning.
        try:
            self._virtual_sites = self._find_virtual_sites(mols)
        except Exception as e:
            _logger.warning(f"Couldn't find the molecules with virtual sites: {e}")
            self._virtual_sites = None

    def _set_dynamics_kwargs(self):
        """
        Set the options used to create the dynamics objects and GCMC samplers.
        """
        # Update the trajectory page size.
        if self._config.page_size is not None:
            # Convert from MB to bytes.
            page_size = int(self._config.page_size * 1024 * 1024)

            # Set the new page size.
            _sr.base.PageCache.set_max_page_size(page_size)

        # Add the OpenCL platform index to the extra args.
        if self._config.platform == "opencl":
            self._config._extra_args["opencl_platform_index"] = (
                self._config.opencl_platform_index
            )

        # Common kwargs shared by both dynamics and GCMC sampling.
        self._common_kwargs = {
            "cutoff": self._config.cutoff,
            "cutoff_type": self._config.cutoff_type,
            "platform": self._config.platform,
            "precision": self._config.precision,
            "rest2_selection": self._config.rest2_selection,
            "shift_coulomb": self._config.shift_coulomb,
            "shift_delta": self._config.shift_delta,
            "swap_end_states": self._config.swap_end_states,
            "temperature": self._config.temperature,
        }

        # Create the default dynamics kwargs dictionary.
        self._dynamics_kwargs = {
            **self._common_kwargs,
            "barostat_frequency": self._config.barostat_frequency,
            "com_reset_frequency": self._config.com_reset_frequency,
            "constraint": self._config.constraint,
            "dynamic_constraints": self._config.dynamic_constraints,
            "include_constrained_energies": self._config.include_constrained_energies,
            "integrator": self._config.integrator,
            "map": self._config._extra_args,
            "perturbable_constraint": self._config.perturbable_constraint,
            "pressure": self._config.pressure if self._has_water else None,
            "restraints": self._config.restraints,
            "schedule": (
                self._ml_schedule
                if self._ml_schedule is not None
                else self._config.lambda_schedule
            ),
            "surface_tension": self._config.surface_tension,
            "timestep": self._config.timestep,
            "vacuum": not self._has_space,
        }

        # Create the GCMC specific kwargs dictionary.
        if self._config.gcmc:
            self._gcmc_kwargs = {
                **self._common_kwargs,
                "bulk_sampling_probability": self._config.gcmc_bulk_sampling_probability,
                "excess_chemical_potential": str(
                    self._config.gcmc_excess_chemical_potential
                ),
                "lambda_schedule": self._config.lambda_schedule,
                "no_logger": True,
                "num_ghost_waters": self._config.gcmc_num_waters,
                "overwrite": self._config.overwrite,
                "reference": self._config.gcmc_selection,
                "restart": self._is_restart,
                "softcore_form": self._config.softcore_form,
                "taylor_power": self._config.taylor_power,
                "beutler_alpha": self._config.beutler_alpha,
                "standard_volume": str(self._config.gcmc_standard_volume),
                "tolerance": self._config.gcmc_tolerance,
                "batch_size": self._config.gcmc_batch_size,
                "num_attempts": self._config.gcmc_num_attempts,
            }
            # The radius is left unresolved when sampling the entire simulation box.
            if not isinstance(self._config.gcmc_radius, str):
                self._gcmc_kwargs["radius"] = str(self._config.gcmc_radius)
            if self._config.platform == "opencl":
                self._gcmc_kwargs["opencl_platform_index"] = (
                    self._config.opencl_platform_index
                )
        else:
            self._gcmc_kwargs = None

        # Reverse the lambda schedule when swapping end states so that the
        # schedule progresses from the perturbed end state to the reference.
        # (The GCMC schedule is reversed inside loch itself.)
        if self._config.swap_end_states:
            self._dynamics_kwargs["schedule"] = self._dynamics_kwargs[
                "schedule"
            ].reverse()

        # The options used to create an ML engine wherever dynamics are created.
        from .._utils._ml import ml_options

        self._ml = ml_options(self._config, self._ml_mol_num)

    def _minimise_mm(self, dynamics, mm_dynamics):
        """
        Minimise the positions of an ML dynamics object with an MM one for the
        same system and lambda value, before it is minimised with the ML model.
        The ML molecule's MM bonded terms hold it together while the rest of
        the system relaxes, which the ML model alone can't.

        Parameters
        ----------

        dynamics: :class: `Dynamics <sire.mol.Dynamics>`
            The ML dynamics object, whose positions are updated.

        mm_dynamics: :class: `Dynamics <sire.mol.Dynamics>`
            The MM dynamics object.
        """
        context = dynamics.context()
        mm_context = mm_dynamics.context()

        state = context.getState(getPositions=True)
        mm_context.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
        mm_context.setPositions(state.getPositions())

        _logger.info("Minimising with the MM force field before the ML model")
        mm_dynamics.minimise(timeout=self._config.timeout)

        context.setPositions(mm_context.getState(getPositions=True).getPositions())
        dynamics.clear_energy_cache()

    def _limit_sire_threads(self):
        """
        Find the GPU devices, and limit the number of CPU threads available to
        Sire when running on GPUs in parallel.
        """
        # The physical GPU devices available to this run, as listed by the
        # visible-devices environment variable for the chosen platform.
        self._gpu_devices = []

        # The maximum number of Sire CPU threads during dynamics and while
        # checkpointing, or None if it isn't limited.
        self._sire_threads = None
        self._checkpoint_sire_threads = None

        # Undo any limit set by an earlier runner in this process.
        if RunnerBase._total_sire_threads is None:
            RunnerBase._total_sire_threads = _sr.legacy.Base.get_max_num_threads()
        total_threads = RunnerBase._total_sire_threads
        _sr.legacy.Base.set_max_num_threads(total_threads)

        # Limit the number of CPU threads available to Sire when running in parallel.
        if self._is_gpu:
            # Get the available GPU devices. Subclasses re-use this list rather
            # than querying the environment again.
            self._gpu_devices = self._get_gpu_devices(
                self._config.platform,
                self._config.oversubscription_factor,
            )

            # Work out the number of GPU workers.
            num_gpu_workers = (
                len(self._gpu_devices) * self._config.oversubscription_factor
            )

            # Adjust based on the maximum number of GPUs.
            if self._config.max_gpus is not None:
                num_gpu_workers = min(
                    self._config.max_gpus * self._config.oversubscription_factor,
                    num_gpu_workers,
                )

            # Divide the threads by the number of GPUs and oversubscribe factor.
            sire_threads = max(1, total_threads // num_gpu_workers)

            if self._config.max_sire_threads is not None:
                if self._config.max_sire_threads > sire_threads:
                    _logger.warning(
                        f"Requested 'max_sire_threads' of {self._config.max_sire_threads} exceeds "
                        f"the calculated maximum of {sire_threads}"
                    )
                sire_threads = self._config.max_sire_threads

            _logger.info(f"Setting maximum Sire CPU threads to {sire_threads}")

            # Update the maximum number of threads.
            self._sire_threads = sire_threads
            _sr.legacy.Base.set_max_num_threads(sire_threads)

            # Checkpoints never overlap one another, so they can use every
            # thread unless the user has set a limit.
            if self._config.max_sire_threads is None:
                self._checkpoint_sire_threads = total_threads
            else:
                self._checkpoint_sire_threads = sire_threads

    @_contextmanager
    def _checkpoint_threads(self):
        """
        Raise the maximum number of Sire CPU threads while checkpoint files
        are written, restoring the limit for dynamics afterwards.
        """
        if self._checkpoint_sire_threads == self._sire_threads:
            yield
            return

        _sr.legacy.Base.set_max_num_threads(self._checkpoint_sire_threads)
        try:
            yield
        finally:
            _sr.legacy.Base.set_max_num_threads(self._sire_threads)

    def _set_tuned_pme_parameters(self):
        """
        Tune the PME parameters for a new run, saving them so that restarts
        reuse the same values, or load the values saved by a previous run.
        """
        import yaml as _yaml

        # cuPotential chooses its own PME parameters.
        if self._use_cupotential:
            return

        pme_file = _Path(self._filenames["pme"])

        has_pme_options = any(
            getattr(self._config, option) is not None
            for option in ["pme_alpha", "pme_grid", "pme_spacing"]
        )

        if self._is_restart:
            if pme_file.exists():
                with open(pme_file) as f:
                    params = _yaml.safe_load(f)
                _logger.info(
                    f"Using PME parameters from {pme_file}: {self._describe_pme(params)}"
                )
                self._config._extra_args["pme_alpha"] = params["pme_alpha"]
                self._config._extra_args["pme_grid"] = params["pme_grid"]
            elif self._config.tune_pme and not has_pme_options:
                _logger.info(
                    "No saved PME parameters for this restart, so using the "
                    "default PME parameters"
                )
            return

        if pme_file.exists():
            pme_file.unlink()

        if (
            not self._config.tune_pme
            or has_pme_options
            or not self._has_space
            or self._config.cutoff_type != "pme"
            or self._config.platform not in ["cuda", "opencl"]
        ):
            return

        from sire.convert.openmm import tune_pme as _tune_pme

        system = self._system[0] if isinstance(self._system, list) else self._system

        _logger.info("Tuning PME parameters")

        try:
            params = _tune_pme(
                system, device=0, return_errors=True, **self._dynamics_kwargs
            )
        except Exception as e:
            _logger.warning(
                f"PME tuning failed, so using the default PME parameters: {str(e)}"
            )
            return

        error = f"relative force error {params['pme_error']:.2e} (target {params['pme_target_error']:.2e})"

        if params["pme_error"] == float("inf"):
            _logger.warning(
                "PME tuning wasn't possible for this system, so using the default "
                "PME parameters"
            )
            return

        if "pme_alpha" not in params:
            _logger.info(f"The default PME parameters are already the fastest, {error}")
            return

        _logger.info(f"Using tuned PME parameters: {self._describe_pme(params)}")

        _dict_to_yaml(params, str(pme_file))
        self._config._extra_args["pme_alpha"] = params["pme_alpha"]
        self._config._extra_args["pme_grid"] = params["pme_grid"]

    @staticmethod
    def _describe_pme(params):
        """
        A description of tuned PME parameters for the log.

        Parameters
        ----------

        params : dict
            The tuned PME parameters, and their relative force errors if known.

        Returns
        -------

        description : str
            The parameters, rounded for reading.
        """
        description = (
            f"alpha={params['pme_alpha']:.4f} nm^-1, grid={params['pme_grid']}"
        )
        if "pme_error" in params and "pme_target_error" in params:
            description += (
                f", relative force error {params['pme_error']:.2e} "
                f"(target {params['pme_target_error']:.2e})"
            )
        return description

    @property
    def _is_abfe_bound(self):
        """
        Whether this is the bound leg of an ABFE simulation: annihilate/decouple
        schedule with a solvated protein present. False for the free leg (ligand
        in solvent, no protein), even though it may use the same lambda schedule.
        """
        return (
            self._config._lambda_schedule_name in ("annihilate", "decouple")
            and self._has_protein
            and self._has_water
        )

    @property
    def _is_abfe_schedule(self):
        """
        Whether the lambda schedule decouples or annihilates the perturbable
        molecule, including ABFE schedules passed as objects, e.g. from decouple().
        """
        schedule_name = self._config._lambda_schedule_name
        return schedule_name in ("annihilate", "decouple") or (
            schedule_name is None
            and self._config._lambda_schedule.get_stages()
            in (["decharge", "annihilate"], ["decharge", "decouple"])
        )

    @property
    def _is_ring_break(self):
        """
        Whether this is a ring-breaking (or ring-making) simulation, i.e. one
        using the 'ring_break_morph' lambda schedule, or its reverse.
        """
        return self._config._lambda_schedule_name in (
            "ring_break_morph",
            "reverse_ring_break_morph",
        )

    def _has_restraints(self, restraint_type):
        """
        Return whether any of the user-supplied restraints are of the given type.
        """
        return any(
            isinstance(restraint, restraint_type)
            for restraint in self._config.restraints or []
        )

    def _add_boresch_restraint(self, device=None):
        """
        Generate a Boresch restraint for an ABFE bound leg with no user-supplied
        Boresch restraint, and add it to the restraints passed to the dynamics.
        It isn't added to the config, since it is generated after the config is
        written, and is instead saved separately for reuse on restart.

        Parameters
        ----------

        device : int, optional
            GPU device number to use for the restraint-search run.
        """
        if not self._is_abfe_bound or self._has_restraints(_sr.mm.BoreschRestraints):
            return

        try:
            restraints = self._generate_boresch_restraint(device=device)
        except Exception as e:
            msg = f"Unable to generate Boresch restraint for ABFE simulation: {e}"
            _logger.error(msg)
            raise RuntimeError(msg)

        for restraint in restraints:
            _logger.info(f"Boresch restraint: {restraint}")

        self._dynamics_kwargs["restraints"] = (
            self._dynamics_kwargs["restraints"] or []
        ) + [restraints]

    def _generate_morse_restraints(self):
        """
        Return the pair of Morse restraints required by the 'ring_break_morph'
        lambda schedule, or its reverse. Called automatically when running a
        ring-breaking simulation with no user-supplied Morse restraints.

        The "hard" restraint directly replaces the harmonic bond that is broken
        (or formed) by the perturbation, inheriting its force constant and
        equilibrium length. The "soft" restraint acts on the same pair of atoms
        and holds the broken fragment in place while the hard restraint is
        switched off.

        Returns
        -------

        restraints: [sire.mm.MorsePotentialRestraints]
            The hard and soft Morse restraints, in the order expected by the
            schedule's 'morse_hard' and 'morse_soft' levers.

        Notes
        -----

        As a side effect, ``self._system`` is updated with the replacement of
        the broken bond by the hard Morse potential.
        """
        from sire.restraints import morse_potential as _morse_potential

        _logger.info(
            "No Morse restraints supplied for ring-breaking perturbation. "
            "Generating default Morse restraints."
        )

        hard_restraints, self._system = _morse_potential(
            self._system,
            de=self._config.morse_hard_well_depth,
            auto_parametrise=True,
            direct_morse_replacement=True,
            name="morse_hard",
        )

        # Restrain the same pair of atoms as the hard restraint, at the same
        # equilibrium distance.
        soft_restraints, _ = _morse_potential(
            self._system,
            atoms0=hard_restraints[0].atom0(),
            atoms1=hard_restraints[0].atom1(),
            r0=hard_restraints[0].r0(),
            k=self._config.morse_soft_force_constant,
            de=self._config.morse_soft_well_depth,
            auto_parametrise=False,
            direct_morse_replacement=False,
            name="morse_soft",
        )

        _logger.info(f"Hard Morse restraint: {hard_restraints[0]}")
        _logger.info(f"Soft Morse restraint: {soft_restraints[0]}")

        return [hard_restraints, soft_restraints]

    @staticmethod
    def _boresch_search_protocol(system):
        """
        Return the Boresch restraint search protocol to use for the system:
        "rxrx", or "aldeghi" if the system can't be used with RXRX.

        Raises
        ------

        ValueError
            If the system can't be used with either protocol.
        """
        from sire.restraints import check_boresch_search

        try:
            check_boresch_search(system, protocol="rxrx")
        except ValueError as e:
            # Raise failures that apply to both protocols.
            check_boresch_search(system, protocol="aldeghi")
            _logger.warning(
                f"RXRX Boresch restraint search cannot be used for this system: {e} "
                "Falling back to the Aldeghi protocol."
            )
            return "aldeghi"

        return "rxrx"

    def _generate_boresch_restraint(self, device=None):
        """
        Return a Boresch restraint for the ABFE simulation, either by loading
        one saved from a previous run or by running a short lambda=0 trajectory.
        Called automatically before minimisation/equilibration of the production
        windows/replicas when the simulation is ABFE and no Boresch restraint has
        been supplied.

        The input system is assumed to already be equilibrated (SOMD2 does not
        run a separate equilibration stage for the restraint search); it is
        minimised using the production minimisation settings, then a short
        trajectory is run at lambda=0, matching the dynamics settings used for
        production, to derive the restraint geometry and force constants.

        Parameters
        ----------

        device : int, optional
            GPU device number to use for the restraint-search run.

        Returns
        -------

        restraints : sire.mm.BoreschRestraints

        Notes
        -----

        As a side effect, when the restraint is generated (rather than reused
        from a checkpointed restart), ``self._system`` is re-seeded from the
        least-strained trajectory frame returned by ``boresch_search``. The
        restraint equilibrium values are trajectory averages, so the input
        structure is generally not consistent with them; starting production
        from it instead would leave the restraint badly strained at t=0 and can
        blow the simulation up as the restraint is switched on.

        The cached restraint is only reused on a genuine (checkpointed) restart,
        where it must be kept identical to the one the accumulated free energy
        was computed with. When there is no checkpoint (a fresh run, or a crash
        before any progress was checkpointed) the restraint is regenerated. This
        avoids getting pinned to a restraint that is itself the cause of the
        crash: reusing it and re-seeding the same frame would just reproduce the
        crash on every restart, whereas a fresh search may pick a different frame
        or anchor, and re-seeds ``self._system`` naturally.
        """
        from sire.restraints import boresch_search

        restraint_file = str(self._config.output_directory / "abfe_restraint.s3")

        # Only reuse a saved restraint when continuing an actual checkpointed
        # restart: the restraint must match the one the accumulated free energy
        # was computed with, and the coordinates come from the checkpoint (so no
        # re-seeding is needed). Deliberately do NOT reuse it when there is no
        # checkpoint - see the Notes above.
        if self._is_restart:
            if not _Path(restraint_file).exists():
                raise FileNotFoundError(
                    "Restarting an ABFE bound-leg simulation, but no saved "
                    f"restraint was found at {restraint_file}. The restraint "
                    "cannot be regenerated mid-simulation without invalidating "
                    "the accumulated free energy."
                )

            _logger.info(f"Loading existing Boresch restraint from {restraint_file}")
            restraints = _sr.stream.load(restraint_file)

            from sire.restraints import get_standard_state_correction

            correction = get_standard_state_correction(
                restraints[0], temperature=self._config.temperature
            )
            self._standard_state_correction = float(
                correction.to(_sr.units.kcal_per_mol)
            )

            return restraints

        _logger.info(
            "No Boresch restraint supplied for ABFE. Running Boresch restraint search."
        )

        # Both protocols need a minimum number of trajectory frames.
        min_frames = 50
        num_frames = int(
            round(
                float(
                    self._config.restraint_search_time
                    / self._config.restraint_search_frequency
                ),
                6,
            )
        )
        if num_frames < min_frames:
            raise ValueError(
                f"The restraint search trajectory would only save {num_frames} "
                f"frames, but at least {min_frames} are required. Increase "
                "'restraint_search_time' or decrease 'restraint_search_frequency'."
            )

        protocol = self._boresch_search_protocol(self._system)

        search_system = self._system

        if self._config.minimise:
            constraint = self._config.constraint
            perturbable_constraint = self._config.perturbable_constraint

            # Don't use constraints during minimisation.
            if not self._config.minimisation_constraints:
                constraint = "none"
                perturbable_constraint = "none"

            min_dynamics_kwargs = self._dynamics_kwargs.copy()
            min_dynamics_kwargs.update(
                {
                    "device": device,
                    "lambda_value": 0.0,
                    "constraint": constraint,
                    "perturbable_constraint": perturbable_constraint,
                }
            )

            min_dynamics = search_system.dynamics(**min_dynamics_kwargs)
            min_dynamics.minimise(timeout=self._config.timeout)
            search_system = min_dynamics.commit()

        dynamics_kwargs = self._dynamics_kwargs.copy()
        dynamics_kwargs.update(
            {
                "device": device,
                "lambda_value": 0.0,
            }
        )

        dynamics = search_system.dynamics(**dynamics_kwargs)
        dynamics.run(
            self._config.restraint_search_time,
            energy_frequency=0,
            frame_frequency=self._config.restraint_search_frequency,
            save_velocities=False,
            auto_fix_minimise=self._config.auto_fix_minimise,
            save_crash_report=self._config.save_crash_report,
        )
        search_system = dynamics.commit()

        # The restraint lever must match the one used by the ABFE schedules.
        search_kwargs = {
            "temperature": self._config.temperature,
            "restraint_lever": "split",
            "min_frames": min_frames,
        }
        if self._config.restraint_search_receptor_selection is not None:
            search_kwargs["receptor_selection"] = (
                self._config.restraint_search_receptor_selection
            )

        try:
            restraints, correction, starting_structure = boresch_search(
                search_system, protocol=protocol, **search_kwargs
            )
        except ValueError as e:
            if protocol != "rxrx":
                raise
            _logger.warning(
                f"RXRX Boresch restraint search failed: {e} "
                "Falling back to the Aldeghi protocol."
            )
            protocol = "aldeghi"
            restraints, correction, starting_structure = boresch_search(
                search_system, protocol=protocol, **search_kwargs
            )

        # Cache so it can be written into the energy trajectory parquet
        # metadata (see _checkpoint), letting analysis code automatically
        # apply the correction without needing to scan the logs.
        self._standard_state_correction = float(correction.to(_sr.units.kcal_per_mol))
        _logger.info(
            f"Boresch restraint generated using the {protocol} protocol. "
            "Standard state correction: "
            f"{self._standard_state_correction:.4f} kcal mol-1"
        )

        # Re-seed production from the least-strained frame so the restraint is
        # essentially relaxed at t=0 (see the docstring Notes). The frame comes
        # from the perturbable search system, so link its properties back to the
        # reference (lambda=0) end state, matching how the seed systems are
        # handled elsewhere (see _perturbed_system), and drop the search
        # trajectory frames so only the single starting snapshot is retained.
        starting_structure = _sr.morph.link_to_reference(starting_structure)
        starting_structure.delete_all_frames()
        starting_structure.set_time(self._system.time())
        self._system = starting_structure

        # Save so that a genuine (checkpointed) restart can reuse the exact same
        # restraint without re-running the search.
        _sr.stream.save(restraints, restraint_file)

        return restraints

    def _check_space(self):
        """
        Check if the system has a periodic space.

        Returns
        -------

        has_space: bool
            Whether the system has a periodic space.
        """
        if (
            self._system.has_property("space")
            and self._system.property("space").is_periodic()
        ):
            return True
        else:
            _logger.info("No periodic space detected. Assuming vacuum simulation.")
            if self._config.cutoff_type != "none":
                _logger.info(
                    "Cannot use PME for non-periodic simulations. Using no cutoff instead."
                )
                self._config.cutoff_type = "none"
            return False

    def _check_end_state_constraints(self):
        """
        Internal function to check whether the constraints are the same at the two
        end states.

        Sets self._end_state_constraints_differ, which records whether any
        constrained bond length changes with lambda.
        """

        self._end_state_constraints_differ = False

        # Find all perturbable molecules in the system..
        pert_mols = self._system.molecules("property is_perturbable")

        # cuPotential is CUDA only, so can't be used for the CPU context.
        extra_args = {
            k: v for k, v in self._config._extra_args.items() if k != "use_cupotential"
        }

        # Check constraints at lambda = 0 and lambda = 1 for each perturbable molecule.
        for mol in pert_mols:
            # Create a dynamics object.
            d = mol.dynamics(
                constraint=self._config.constraint,
                perturbable_constraint=self._config.perturbable_constraint,
                platform="cpu",
                map=extra_args,
            )

            # Get the constraints at lambda = 0.
            constraints0 = d.get_constraints()

            # Update to lambda = 1.
            d.set_lambda(1)

            # Get the constraints at lambda = 1.
            constraints1 = d.get_constraints()

            # Check for equivalence.
            if len(constraints0) != len(constraints1):
                self._end_state_constraints_differ = True
                _logger.info(
                    f"Constraints are at not the same at {_lam_sym} = 0 and {_lam_sym} = 1."
                )
            else:
                for c0, c1 in zip(constraints0, constraints1):
                    if c0 != c1:
                        self._end_state_constraints_differ = True
                        _logger.info(
                            f"Constraints are at not the same at {_lam_sym} = 0 and {_lam_sym} = 1."
                        )
                        break

    @staticmethod
    def _get_charge_difference(system):
        """
        Internal function to check the charge difference between the two end states.

        Parameters
        ----------

        system: :class: `System <sire.system.System>`
            The system to be perturbed.

        Returns
        -------

        charge_diff: int
            The charge difference between the perturbed and reference states.
        """

        reference = _sr.morph.link_to_reference(system).charge().value()
        perturbed = _sr.morph.link_to_perturbed(system).charge().value()

        # Off-site charges are held as a molecule property, not on the atoms,
        # so they are invisible to charge() above.
        try:
            vsite_mols = system.molecules("property vs_charges0")
        except KeyError:
            vsite_mols = []

        for mol in vsite_mols:
            reference += sum(float(x) for x in mol.property("vs_charges0"))
            perturbed += sum(float(x) for x in mol.property("vs_charges1"))

        return perturbed - reference

    def _save_alchemical_ion_indices(self, mol_indices):
        """
        Persist the absolute molecule index of each alchemical ion to a small,
        dedicated file in the output directory, independent of the per-window
        (regular runner) or shared (repex) checkpoint formats. This allows a
        restart to reuse the exact same ion(s) chosen in the original run.

        Parameters
        ----------

        mol_indices: [int]
            The absolute molecule index of each alchemical ion.
        """
        import numpy as _np

        path = self._config.output_directory / "alchemical_ions.npz"
        _np.savez(path, mol_indices=_np.array(mol_indices, dtype=int))

    def _load_alchemical_ion_indices(self):
        """
        Load the absolute molecule index of each alchemical ion previously
        stored by `_save_alchemical_ion_indices`, if present.

        Returns
        -------

        mol_indices: [int], None
            The absolute molecule index of each alchemical ion, or None if no
            stored indices are available (e.g. a fresh run, or a restart from
            an output directory that predates this feature).
        """
        import numpy as _np

        path = self._config.output_directory / "alchemical_ions.npz"
        try:
            return _np.load(path)["mol_indices"].tolist()
        except Exception:
            return None

    @staticmethod
    def _create_alchemical_ions(
        system, charge_diff, restraint_distance=None, mol_indices=None
    ):
        """
        Internal function to create alchemical ions to maintain a constant charge.

        Parameters
        ----------

        system: :class: `System <sire.system.System>`
            The system to be perturbed.

        charge_diff: int
            The charge difference between perturbed and reference states.

        mol_indices: [int]
            The absolute molecule index (position in `system.molecules()`) of
            each water, or free counter-ion, to convert into an alchemical ion.
            If provided, these molecules are converted directly, bypassing the
            "furthest molecules" search. Used on restart to reproduce the exact
            same ion(s) chosen in the original run, independent of any GCMC
            state or changes to the search heuristic. Must have the same length
            as `abs(charge_diff)`.

        Returns
        -------

        system: :class: `System <sire.system.System>`
            The perturbed system with alchemical ions added.

        restraints: :class: `Restraints <sire.restraints.Restraints>`
            The coalchemical restraints, or None if no restraint distance
            was specified.

        ion_indices: [int]
            The perturbable-molecule index of each alchemical ion that was
            added, suitable for use with
            `LambdaSchedule.set_molecule_schedule <sire.cas.LambdaSchedule>`.

        ion_mol_indices: [int]
            The absolute molecule index (position in `system.molecules()`,
            prior to any conversion) of each alchemical ion that was added.
            Suitable for passing back in as `mol_indices` on a restart.

        Notes
        -----

        Existing ion parameters are preferred. A free ion of the required
        type, with the most common parameters for that type, is used as a
        template to perturb the furthest water(s) into.
        Failing that, the furthest free counter-ion(s) are perturbed into
        water. Any remaining charge is balanced by perturbing the furthest
        water(s) into a template ion for the water model.
        """

        from sire.legacy.IO import createChlorineIon as _createChlorineIon
        from sire.legacy.IO import createSodiumIon as _createSodiumIon

        from sire.maths import Vector as _Vector

        # Clone the system.
        system = system.clone()

        # Work out the centre of mass for the perturbable region. If a restraint
        # distance is specified, then we will keep ions away from this region.
        if restraint_distance is not None:
            # Store the space.
            space = system.space()

            # Work out the centre of geometry of the perturbable molecule.
            pert_atoms = system["property is_perturbable"].atoms()

            # Compute the centre of geometry.
            centre = pert_atoms[0].coordinates()
            target = centre.__deepcopy__()
            for atom in pert_atoms[1:]:
                delta = space.calc_dist_vector(target, atom.coordinates())
                centre += target + _Vector(delta.x(), delta.y(), delta.z())
            centre /= len(pert_atoms)

            # Work out the atom closest to the centre of geometry.
            com_atom = system[
                f"closest 1 atoms to {centre.x().value(), centre.y().value(), centre.z().value()}"
            ]

        def _free_ions(element):
            try:
                mols = system[f"element {element}"].molecules()
            except KeyError:
                return []
            return [mol for mol in mols if mol.num_atoms() == 1]

        def _common_ions(ions, name):
            # Ions with the most common parameters, so that the choice doesn't depend
            # on others in the system, such as crystallographic ions in a protein.
            groups = {}
            for ion in ions:
                atom = ion.atoms()[0]
                key = (str(atom.property("charge")), str(atom.property("LJ")))
                groups.setdefault(key, []).append(ion)
            if len(groups) > 1:
                _logger.warning(
                    f"Found {len(groups)} different parameter sets for free {name} "
                    f"ions, so using the most common: {', '.join(f'{len(v)} x {k[1]}' for k, v in groups.items())}"
                )
            return max(groups.values(), key=len, default=[])

        # The number of alchemical ions is the absolute charge difference.
        num_ions = abs(charge_diff)

        # The ion that balances the charge, and its counter-ion.
        if charge_diff > 0:
            ion_str, ion_elem, counter_str, counter_elem = "Cl-", "Cl", "Na+", "Na"
            create_ion = _createChlorineIon
        else:
            ion_str, ion_elem, counter_str, counter_elem = "Na+", "Na", "Cl-", "Cl"
            create_ion = _createSodiumIon

        # Use a free ion of the required type as a parameter template, if present.
        ion_templates = _common_ions(_free_ions(ion_elem), ion_str)
        ion_template = ion_templates[0] if ion_templates else None
        if ion_template is not None:
            _logger.debug(f"Found {ion_str} ion in system.")

        waters = system["water"].molecules()
        water_template = waters[0]

        if mol_indices is not None:
            if len(mol_indices) != num_ions:
                raise ValueError(
                    f"Number of stored alchemical-ion molecule indices "
                    f"({len(mol_indices)}) does not match the current charge "
                    f"difference ({num_ions} ions required)."
                )

            # Reuse the exact molecules chosen in the original run.
            all_mols = system.molecules()
            mols = [all_mols[idx] for idx in mol_indices]
        else:
            # Reference coordinates.
            coords = system.molecules("property is_perturbable").coordinates()

            # Without a template, perturb the furthest free counter-ions to water.
            mols = []
            if ion_template is None:
                space = system.space()
                counter_ions = sorted(
                    _common_ions(_free_ions(counter_elem), counter_str),
                    key=lambda mol: float(space.calc_dist(coords, mol.coordinates())),
                    reverse=True,
                )
                mols = counter_ions[:num_ions]

            # Balance any remaining charge by perturbing the furthest waters.
            num_waters = num_ions - len(mols)
            if num_waters > 0:
                # Make sure there are enough waters to convert. The charge
                # difference should never be this large, but it prevents a
                # crash if it is.
                if num_waters > len(waters):
                    raise ValueError(
                        f"Insufficient waters to convert to ions. {num_waters} "
                        f"required, {len(waters)} available."
                    )

                coord_string = (
                    f"{coords[0].value()}, {coords[1].value()}, {coords[2].value()}"
                )
                mols += list(
                    system[
                        f"furthest {num_waters} waters from {coord_string}"
                    ].molecules()
                )

        # Determine the water model.
        if water_template.num_atoms() == 3:
            model = "tip3p"
        elif water_template.num_atoms() == 4:
            model = "tip4p"
        elif water_template.num_atoms() == 5:
            # Note that AMBER has no ion model for tip5p.
            model = "tip4p"

        # Store the molecule numbers for the system.
        numbers = system.numbers()

        # Create a null set of coalchemical restraints.
        restraints = None

        # Store the molecule numbers of the alchemical ions.
        ion_numbers = []

        # Store the absolute molecule index of each alchemical ion (prior to
        # conversion), for persisting across restarts.
        ion_mol_indices = []

        # Create the ions.
        for mol in mols:
            # Free counter-ions are perturbed to water, everything else is a water.
            is_reverse = mol.num_atoms() == 1

            # Create an alchemical ion: ion --> water.
            if is_reverse:
                # Only the oxygen is aligned to the ion, so move the whole water there.
                delta = mol.coordinates() - water_template["element O"].coordinates()
                water = water_template.move().translate(delta).commit()
                merged = _sr.morph.merge(mol, water, map={"as_new_molecule": False})
            # Create an alchemical ion: water --> ion.
            else:
                if ion_template is None:
                    _logger.debug(
                        f"Creating {ion_str} ion from {model} water template."
                    )
                    ion = create_ion(mol["element O"].coordinates(), model)
                else:
                    ion = ion_template
                merged = _sr.morph.merge(mol, ion, map={"as_new_molecule": False})

            # Flag that this an alchemical ion.
            merged = merged.edit().set_property("is_alchemical_ion", True).commit()

            # If necessary, add a restraint to keep the ion away from the
            # perturbable molecule. The ion always maps to the oxygen atom of the
            # water, which is the first atom in the merged molecule in either
            # direction.
            if restraint_distance is not None:
                from sire.restraints import inverse_distance as _inverse_distance

                restraint = _inverse_distance(
                    system,
                    com_atom,
                    merged[0],
                    restraint_distance,
                )

                if restraints is None:
                    restraints = restraint
                else:
                    restraints.add(restraint)

            # Update the system.
            system.update(merged)

            # Record the molecule number of the alchemical ion.
            ion_numbers.append(mol.number())

            # Get the index of the perturbed molecule.
            index = numbers.index(mol.number())
            ion_mol_indices.append(index)

            # Log that we are adding an alchemical ion.
            if is_reverse:
                _logger.info(
                    f"{counter_str} ion at molecule index {index} will be perturbed "
                    "to a water to keep charge constant."
                )
            else:
                _logger.info(
                    f"Water at molecule index {index} will be perturbed to a "
                    f"{ion_str} ion to keep charge constant."
                )

        # Work out the perturbable-molecule index of each alchemical ion, now
        # that the full system (existing perturbable molecule(s) plus all of
        # the newly merged ions) is in its final state. This index is what
        # Sire's LambdaSchedule.set_molecule_schedule() expects, and depends on
        # the relative order of *all* perturbable molecules in the system, so
        # it can only be computed once every ion has been added.
        perturbable_mols = system.molecules()["perturbable"].molecules()
        ion_indices = [perturbable_mols.find(system[number]) for number in ion_numbers]

        return system, restraints, ion_indices, ion_mol_indices

    @staticmethod
    def _create_filenames(lambda_array, lambda_value, output_directory, restart=False):
        # Create incremental file name for current restart.
        def increment_filename(base_filename, suffix):
            file_number = 0
            file_path = _Path(output_directory)
            while True:
                filename = (
                    f"{base_filename}_{file_number}.{suffix}"
                    if file_number > 0
                    else f"{base_filename}.{suffix}"
                )
                full_path = file_path / filename
                if not full_path.exists():
                    return filename
                file_number += 1

        if lambda_value not in lambda_array:
            raise ValueError("lambda_value not in lambda_array")
        lam = f"{lambda_value:.5f}"
        filenames = {}
        filenames["checkpoint"] = str(output_directory / f"checkpoint_{lam}.s3")
        filenames["checkpoint_state"] = str(output_directory / f"checkpoint_{lam}.npz")
        filenames["energy_traj"] = str(output_directory / f"energy_traj_{lam}.parquet")
        filenames["trajectory"] = str(output_directory / f"traj_{lam}.dcd")
        filenames["trajectory_chunk"] = str(output_directory / f"traj_{lam}_")
        filenames["energy_components"] = str(
            output_directory / f"energy_components_{lam}.parquet"
        )
        filenames["gcmc_ghosts"] = str(output_directory / f"gcmc_ghosts_{lam}.txt")
        filenames["sampler_stats"] = str(output_directory / f"sampler_stats_{lam}.pkl")
        filenames["xml"] = str(output_directory / f"system_{lam}.xml")
        if restart:
            filenames["config"] = str(
                output_directory / increment_filename("config", "yaml")
            )
        else:
            filenames["config"] = str(output_directory / "config.yaml")
        return filenames

    def _prepare_output(self):
        """
        Prepare the output directory and create for simulation, creating the
        file names for each lambda value. The directory is checked for existing
        output and files are deleted if necessary. Incremental file names are
        created for restarts.

        Returns
        -------

        filenames: dict
            Dictionary of file names for each lambda value.
        """
        from pathlib import Path as _Path
        from sys import exit as _exit

        filenames = {}
        deleted = []
        for i, lambda_value in enumerate(self._lambda_values):
            files = self._create_filenames(
                self._lambda_values,
                lambda_value,
                self._config.output_directory,
                self._config.restart,
            )
            filenames[i] = files
            if not self._config.restart:
                for file in files.values():
                    if _Path.exists(_Path(file)):
                        deleted.append(_Path(file))
        if len(deleted) > 0:
            if not self._config.overwrite:
                deleted_str = [str(file) for file in deleted]
                _logger.error(
                    f"The following files already exist, use --overwrite to overwrite them: {list(set((deleted_str)))} \n"
                )
                _exit(1)
            # Loop over files to be deleted, ignoring duplicates.
            for file in list(set(deleted)):
                file.unlink()

        # File names for end-state topologies. This can be used for trajectory
        # visulation and analysis.
        filenames["topology0"] = str(self._config.output_directory / "system0.prm7")
        filenames["topology1"] = str(self._config.output_directory / "system1.prm7")

        # File for the tuned PME parameters, so that restarts can reuse them.
        filenames["pme"] = str(self._config.output_directory / "pme_parameters.yaml")

        return filenames

    def _check_restart(self):
        """
        Check the output directory for a valid restart state.

        Returns
        -------

        is_restart: bool
            Whether the simulation is a restart.

        system: :class: `System <sire.system.System>`, List[:class: `System <sire.system.System>`]
            The system or list of systems to be restarted.
        """

        # List to store systems for each lambda value.
        systems = [None] * len(self._lambda_values)

        for i, lambda_value in enumerate(self._lambda_values):
            # Try to load the checkpoint file.
            try:
                system = _sr.stream.load(self._filenames[i]["checkpoint"])
            except:
                if not self._config.replica_exchange:
                    _logger.warning(
                        f"Unable to load checkpoint file for {_lam_sym}={lambda_value:.5f}, starting from scratch."
                    )
                # Repex requires all files to be present.
                else:
                    msg = f"Unable to load checkpoint file for {_lam_sym}={lambda_value:.5f}."
                    _logger.error(msg)
                    raise ValueError(msg)
            else:
                if self._config.gcmc:
                    num_gcmc_waters = self._config.gcmc_num_waters
                else:
                    num_gcmc_waters = 0
                # Check the system is the same as the reference system.
                are_same, reason = self._systems_are_same(
                    self._system, system, num_gcmc_waters=num_gcmc_waters
                )
                if not are_same:
                    raise ValueError(
                        f"Checkpoint file does not match system for the following reason: {reason}."
                    )
                # Make sure the configuration is consistent.
                try:
                    self._compare_configs(
                        self._last_config, dict(system.property("config"))
                    )
                except Exception as e:
                    config = dict(system.property("config"))
                    _logger.debug(
                        f"last config: {self._last_config}, current config: {config}"
                    )
                    msg = f"Config for {_lam_sym}={lambda_value} does not match previous config: {str(e)}"
                    _logger.error(msg)
                    raise ValueError(msg)
                # Make sure the lambda value is consistent.
                else:
                    lambda_restart = system.property("lambda")
                    try:
                        lambda_restart == lambda_value
                    except:
                        filename = self._filenames[i]["checkpoint"]
                        msg = (
                            f"Lambda value from checkpoint file {filename} for {_lam_sym}={lambda_restart} "
                            f"does not match expected value {_lam_sym}={lambda_value}."
                        )
                        _logger.error(msg)
                        raise ValueError(msg)

                # Store the system to the list.
                systems[i] = _sr.morph.link_to_reference(system)

        # If this is a GCMC simulation, then remove all ghost waters from each of the systems.
        if self._config.gcmc:
            # List to store the indices of the current ghost waters.
            self._restart_ghost_waters = []
            # List to store the current positions.
            self._restart_positions = []
            _logger.info(
                "Determining existing ghost waters from GCMC checkpoint systems"
            )
            for i, system in enumerate(systems):
                # Store the positions of all atoms.
                self._restart_positions.append(_sr.io.get_coords_array(system))
                if system is not None:
                    # Find and log the current ghost waters.
                    try:
                        # Get the water molecule indices.
                        waters = system.molecules().find(system["water"].molecules())

                        # Get the ghost waters and their indices.
                        ghost_waters = system["property is_ghost_water"].molecules()
                        ghost_waters = system.molecules().find(ghost_waters)

                        # Store the indices of the ghost waters in the waters list.
                        idxs = []
                        for index in ghost_waters:
                            idxs.append(waters.index(index))
                        self._restart_ghost_waters.append(idxs)

                    except:
                        pass

                    # Remove the additional GCMC waters from the end of the system.
                    num_ghosts = self._config.gcmc_num_waters
                    for mol in system.molecules()[-num_ghosts:] if num_ghosts else []:
                        _logger.debug(
                            f"Removing GCMC water molecule {mol.number()} for {_lam_sym}={self._lambda_values[i]:.5f}"
                        )
                        system.remove(mol)

        return True, systems

    @staticmethod
    def _compare_configs(config1, config2):
        """
        Internal function to check compatibility between two configuration files.
        """

        if not isinstance(config1, dict):
            raise TypeError("'config1' must be of type 'dict'")
        if not isinstance(config2, dict):
            raise TypeError("'config2' must be of type 'dict'")

        from sire.units import GeneralUnit as _GeneralUnit

        windows = config2.get("torsion_windows")
        if "torsion_windows" not in config1 and windows:
            raise ValueError(
                "Angles that become linear were detected, so torsion windows "
                f"would be applied ({windows}), but the simulation was started "
                "before 'torsion_window' existed. Set 'torsion_window' to "
                "'false' to restart it."
            )

        if not config1.get("rest2_selection") and config2.get("rest2_selection"):
            raise ValueError(
                "The simulation was started with a REST2 region containing all "
                "atoms of the perturbable molecules. Set 'rest2_selection' to "
                "None to restart it."
            )

        # Runs started before 'rest2_profile' existed used the linear profile.
        scale = config1.get("rest2_scale")
        try:
            has_rest2 = scale is not None and float(scale) != 1.0
        except (TypeError, ValueError):
            has_rest2 = False
        if (
            has_rest2
            and "rest2_profile" not in config1
            and config2.get("rest2_profile", "linear") != "linear"
        ):
            raise ValueError(
                "The simulation was started before 'rest2_profile' existed, so it "
                "used the linear REST2 profile. Set 'rest2_profile' to 'linear' to "
                "restart it."
            )

        allowed_diffs = _Config._restart_allowed_diffs
        no_gcmc = not config1.get("gcmc") and not config2.get("gcmc")
        for key in config1.keys():
            # The GCMC options are unused without GCMC, and their defaults have changed.
            if no_gcmc and key.startswith("gcmc_"):
                continue
            if key not in allowed_diffs:
                # Extract the config values.
                v1 = config1[key]
                v2 = config2[key]

                # None config options stored as a Sire property are converted
                # to False, so None and Fasle are equivalent for the purposes of
                # comparison.
                if v1 is None and not v2:
                    continue
                if v2 is None and not v1:
                    continue

                # Early exit equivalence check.
                if v1 == v2:
                    continue

                # Custom lambda schedules are stored as a hexademical string of
                # serialised object. We need to deserialise them before comparison.
                if key == "lambda_schedule":
                    # Standard schedules are stored as strings, so we can compare these directly.
                    if v1 == v2:
                        continue
                    try:
                        v1 = _Config._from_hex(v1)
                    except Exception as e:
                        raise ValueError(
                            f"Unable to deserialise lambda schedule from config1: {str(e)}"
                        )
                    try:
                        v2 = _Config._from_hex(v2)
                    except Exception as e:
                        raise ValueError(
                            f"Unable to deserialise lambda schedule from config2: {str(e)}"
                        )
                    if v1 != v2:
                        raise ValueError(
                            f"{key} has changed since the last run. This is not "
                            "allowed when using the restart option."
                        )
                    continue

                # Restraints are stored as a list of hexadecimal strings of serialised objects.
                # We need to deserialise them before comparison.
                elif key == "restraints":
                    if v1 and v2:
                        if len(v1) != len(v2):
                            raise ValueError(
                                f"Number of restraints has changed since the last run "
                                f"({len(v1)} vs {len(v2)}). This is not allowed when "
                                "using the restart option."
                            )
                        # Deserialise all restraints from both configs.
                        try:
                            deserialized_v1 = [_Config._from_hex(r) for r in v1]
                        except Exception as e:
                            raise ValueError(
                                f"Unable to deserialise restraint from config1: {str(e)}"
                            )
                        try:
                            deserialized_v2 = [_Config._from_hex(r) for r in v2]
                        except Exception as e:
                            raise ValueError(
                                f"Unable to deserialise restraint from config2: {str(e)}"
                            )
                        # Match each restraint in v1 against v2, regardless of order.
                        unmatched = list(deserialized_v2)
                        for r1 in deserialized_v1:
                            for i, r2 in enumerate(unmatched):
                                if r1 == r2:
                                    unmatched.pop(i)
                                    break
                            else:
                                raise ValueError(
                                    f"{key} has changed since the last run. This is not "
                                    "allowed when using the restart option."
                                )
                    continue

                # Convert GeneralUnits to strings for comparison.
                if isinstance(v1, _GeneralUnit):
                    v1 = str(v1)
                if isinstance(v2, _GeneralUnit):
                    v2 = str(v2)

                # Convert Sire containers to lists for comparison.
                try:
                    v1 = v1.to_list()
                except Exception:
                    pass
                try:
                    v2 = v2.to_list()
                except Exception:
                    pass

                if (v1 is None and v2 == False) or (v2 is None and v1 == False):
                    continue
                # The GCMC frequency will be automaticall set if None.
                elif key == "gcmc_frequency" and v1 is None:
                    continue
                elif v1 != v2:
                    msg = (
                        f"{key} has changed since the last run. This is not "
                        "allowed when using the restart option."
                    )
                    if key == "softcore_form":
                        msg += f" Set softcore_form='{v1}' to continue the run."
                    elif key == "pressure" and config2.get("gcmc") is True:
                        msg += (
                            " GCMC simulations are run in the NVT ensemble, so a run "
                            "started with a pressure can't be continued."
                        )
                    raise ValueError(msg)

    def _verify_restart_config(self):
        """
        Verify that the config file matches the config file used to create the
        checkpoint file.
        """
        import yaml as _yaml

        def get_last_config(output_directory):
            """
            Returns the last config file in the output directory.
            """
            import os as _os

            config_files = [
                file
                for file in _os.listdir(output_directory)
                if file.endswith(".yaml") and file.startswith("config")
            ]
            config_files.sort()
            return config_files[-1]

        try:
            last_config = get_last_config(self._config.output_directory)
            with open(self._config.output_directory / last_config) as file:
                _logger.debug(f"Opening config file {last_config}")
                self._last_config = _yaml.safe_load(file)
            config = self._config.as_dict()
        except:
            _logger.info(
                f"No config files found in {self._config.output_directory}, "
                "attempting to retrieve config from lambda = 0 checkpoint file."
            )
            s3_path = self._config.output_directory / "checkpoint_0.00000.s3"
            if s3_path.exists():
                try:
                    system_temp = _sr.stream.load(str(s3_path))
                except:
                    _logger.error(f"Unable to load checkpoint file from {s3_path}.")
                    raise
                else:
                    self._last_config = dict(system_temp.property("config"))
                    config = self._config.as_dict(sire_compatible=True)
                    del system_temp
            else:
                raise OSError(
                    f"No config file found in {self._config.output_directory}. "
                    "Cannot validate restart config without a config.yaml file."
                )

        self._compare_configs(self._last_config, config)

        # Adaptive replica exchange derives each window's sample count from its
        # clock and the energy frequency, so the frequency can't change.
        if self._config.adaptive_repex:
            last = self._last_config.get("energy_frequency")
            if last and not _isclose(
                _sr.u(str(last)).to("ps"), self._config.energy_frequency.to("ps")
            ):
                msg = (
                    "'energy_frequency' can't be changed on restart when using "
                    f"'adaptive_repex'. Set energy_frequency='{last}' to continue "
                    "the run."
                )
                _logger.error(msg)
                raise ValueError(msg)

    @staticmethod
    def _systems_are_same(system0, system1, num_gcmc_waters=0):
        """
        Check for equivalence between a pair of sire systems.

        Parameters
        ----------

        system0: sire.system.System
            The first system to be compared.

        system1: sire.system.System
            The second system to be compared.

        num_gcmc_waters: int
            The number of GCMC ghost waters to ignore in the comparison.

        Returns
        -------

        are_same: bool
            Whether the systems are the same.
        """
        if not isinstance(system0, _System):
            raise TypeError("'system0' must be of type 'sire.system.System'")
        if not isinstance(system1, _System):
            raise TypeError("'system1' must be of type 'sire.system.System'")

        try:
            num_point = system0["water"].molecules()[0].num_atoms()
        except:
            num_point = 0

        # Check for matching number of molecules.
        if not len(system0.molecules()) == len(system1.molecules()) - num_gcmc_waters:
            reason = "number of molecules do not match"
            return False, reason

        # Check for matching number of residues.
        if not len(system0.residues()) == len(system1.residues()) - num_gcmc_waters:
            reason = "number of residues do not match"
            return False, reason

        # Check for matching number of atoms.
        if not len(system0.atoms()) == len(system1.atoms()) - (
            num_gcmc_waters * num_point
        ):
            reason = "number of atoms do not match"
            return False, reason

        return True, None

    @staticmethod
    def _get_gpu_devices(platform, oversubscription_factor=1, log=True):
        """
        Get list of available GPUs from CUDA_VISIBLE_DEVICES,
        OPENCL_VISIBLE_DEVICES, or HIP_VISIBLE_DEVICES.

        Parameters
        ----------

        platform: str
            The GPU platform to be used for simulations.

        oversubscription_factor: int
            The number of concurrent workers per GPU. Default is 1.

        log: bool
            Whether to log the available devices. Default is True.

        Returns
        --------

        available_devices : [int]
            List of available device numbers.
        """

        if not isinstance(platform, str):
            raise TypeError("'platform' must be of type 'str'")

        platform = platform.lower().replace(" ", "")

        if platform not in ["cuda", "opencl", "hip"]:
            raise ValueError("'platform' must be one of 'cuda', 'opencl', or 'hip'.")

        import os as _os

        if platform == "cuda":
            if _os.environ.get("CUDA_VISIBLE_DEVICES") is None:
                raise ValueError("CUDA_VISIBLE_DEVICES not set")
            else:
                available_devices = _os.environ.get("CUDA_VISIBLE_DEVICES").split(",")
                if log:
                    _logger.info(f"CUDA_VISIBLE_DEVICES set to {available_devices}")
        elif platform == "opencl":
            if _os.environ.get("OPENCL_VISIBLE_DEVICES") is None:
                raise ValueError("OPENCL_VISIBLE_DEVICES not set")
            else:
                available_devices = _os.environ.get("OPENCL_VISIBLE_DEVICES").split(",")
                if log:
                    _logger.info(f"OPENCL_VISIBLE_DEVICES set to {available_devices}")
        elif platform == "hip":
            if _os.environ.get("HIP_VISIBLE_DEVICES") is None:
                raise ValueError("HIP_VISIBLE_DEVICES not set")
            else:
                available_devices = _os.environ.get("HIP_VISIBLE_DEVICES").split(",")
                if log:
                    _logger.info(f"HIP_VISIBLE_DEVICES set to {available_devices}")

        num_gpus = len(available_devices)

        if log:
            _logger.info(f"Number of GPUs available: {num_gpus}")
            _logger.info(
                f"Number of concurrent workers per GPU: {oversubscription_factor}"
            )

        return available_devices

    @staticmethod
    def _get_h_mass_factor(system):
        """
        Get the current hydrogen mass factor.

        Parameters
        ----------

        system : :class: `System <sire.system.System>`
            The system of interest.

        Returns

        h_mass_non_water : float
            The mass of the first non-water hydrogen.

        h_mass_water : float
            The mass of the first water hydrogen.
        """

        from sire.mol import Element

        # Store the expected hydrogen mass.
        expected_h_mass = Element("H").mass().value()

        # Get the mass of the first non-water hydrogen.
        try:
            h_mass = system["not water"].molecules()["element H"][0].mass()
            h_mass_non_water = round(h_mass.value() / expected_h_mass, 3)
        except:
            h_mass_non_water = None

        # Get the mass of the first water hydrogen.
        try:
            h_mass = system["water"].molecules()["element H"][0].mass()
            h_mass_water = round(h_mass.value() / expected_h_mass, 3)
        except:
            h_mass_water = None

        return h_mass_non_water, h_mass_water

    @staticmethod
    def _repartition_h_mass(system, factor=1.0):
        """
        Repartition hydrogen masses.

        Parameters
        ----------

        system : :class: `System <sire.system.System>`
            The system to be repartitioned.

        factor :float
            The factor by which hydrogen masses will be scaled.

        Returns
        -------

        system : :class: `System <sire.system.System>`
            The repartitioned system.
        """

        if not isinstance(factor, float):
            raise TypeError("'factor' must be of type 'float'")

        # Early exit if no repartitioning is required.
        if _isclose(factor, 1.0, abs_tol=1e-4):
            return system

        from sire.morph import (
            repartition_hydrogen_masses as _repartition_hydrogen_masses,
        )

        _logger.info(f"Repartitioning hydrogen masses with factor {factor:.3f}")

        return _repartition_hydrogen_masses(
            system,
            mass_factor=factor,
            ignore_water=True,
        )

    def _checkpoint(
        self,
        system,
        index,
        block,
        speed,
        lambda_energy=None,
        lambda_grad=None,
        is_final_block=False,
        context=None,
        gcmc_sampler=None,
        num_energy_rows=None,
    ):
        """
        Save a checkpoint file.

        Parameters
        ----------

        system : :class: `System <sr.system.System>`
            The system to be saved.

        index : int
            The index of the window or replica.

        block : int
            The current block number.

        speed: float
            The speed of the simulation is ns/day.

        lambda_energy : List[float]
            The sampled lambda energy values.

        lambda_grad : List[float]
            Lambda values for finite-difference gradients.

        is_final_block: bool
            Whether this is the final block of the simulation.

        num_energy_rows: int
            The number of energy samples collected since the last checkpoint. If
            None, every window is assumed to have collected a full block.

        Returns
        -------

        result: bool
            Whether the checkpoint was successful.

        index: int
            The index of the window or replica.

        error: Exception
            The exception raised during the checkpoint, if any.
        """

        try:
            from somd2 import get_versions as _get_versions

            versions = _get_versions()

            # Get the lambda value.
            lam = self._lambda_values[index]

            if num_energy_rows is None:
                num_energy_rows = self._energy_per_block

            # -1 is the sentinel for a post-equilibration checkpoint. No
            # energies are collected during equilibration, so skip all
            # parquet-related work in this case.
            is_post_equilibration = block == -1

            # Get the energy trajectory.
            if not is_post_equilibration:
                df = system.energy_trajectory(to_alchemlyb=True, energy_unit="kT")

            # Set the lambda values at which energies were sampled.
            if lambda_energy is None:
                lambda_energy = self._lambda_values

            # Create the metadata.
            if not is_post_equilibration:
                metadata = {
                    "attrs": df.attrs,
                    "versions": versions,
                    "lambda": f"{lam:.5f}",
                    "speed": speed,
                    "temperature": str(self._config.temperature.value()),
                }

                # Add the lambda gradient if available.
                if lambda_grad is not None:
                    metadata["lambda_grad"] = [f"{v:.5f}" for v in lambda_grad]

                # Add the standard state correction, if a Boresch restraint
                # was auto-generated for this ABFE run.
                if self._standard_state_correction is not None:
                    metadata["standard_state_correction"] = (
                        f"{self._standard_state_correction:.6f}"
                    )

            if is_final_block:
                # Assemble and save the final trajectory.
                if self._config.save_trajectories:
                    # Save the final trajectory chunk to file.
                    if self._save_frames and system.num_frames() > 0:
                        traj_filename = (
                            self._filenames[index]["trajectory_chunk"]
                            + f"{block:05d}.dcd"
                        )
                        _sr.save(
                            system.trajectory(),
                            traj_filename,
                            format=["DCD"],
                        )

                    # Create the final trajectory file name.
                    traj_filename = self._filenames[index]["trajectory"]

                    # Glob for the trajectory chunks.
                    traj_chunks = sorted(
                        _glob(f"{self._filenames[index]['trajectory_chunk']}*")
                    )

                    # On a restart, the chunks are added to the end of any
                    # existing final trajectory.
                    if len(traj_chunks) > 0:
                        self._join_trajectory_chunks(
                            traj_chunks, traj_filename, append=self._config.restart
                        )

                # Write the checkpoint system to file.
                self._write_checkpoint_system(
                    system, index, context=context, gcmc_sampler=gcmc_sampler
                )

                # Append the final block's energy data. If no parquet exists
                # yet (e.g. checkpoint_frequency=0), create one from scratch.
                _energy_traj = self._filenames[index]["energy_traj"]
                if _Path(_energy_traj).exists():
                    if num_energy_rows > 0:
                        _parquet_append(_energy_traj, df.iloc[-num_energy_rows:])
                else:
                    _dataframe_to_parquet(df, metadata=metadata, filename=_energy_traj)

            else:
                # Update the starting block if necessary.
                if block <= 0:
                    block = self._start_block

                # Save the current trajectory chunk to file.
                if self._config.save_trajectories:
                    if self._save_frames and system.num_frames() > 0:
                        traj_filename = (
                            self._filenames[index]["trajectory_chunk"]
                            + f"{block:05d}.dcd"
                        )
                        _sr.save(
                            system.trajectory(),
                            traj_filename,
                            format=["DCD"],
                        )

                # Write the checkpoint system to file.
                self._write_checkpoint_system(
                    system, index, context=context, gcmc_sampler=gcmc_sampler
                )

                # Skip parquet creation for post-equilibration checkpoints.
                if not is_post_equilibration:
                    # Create the parquet file name.
                    filename = self._filenames[index]["energy_traj"]

                    # At the start block of a restart, append to the existing
                    # parquet so that historical data is preserved. For fresh
                    # runs, overwrite (or create) the parquet file.
                    if block == self._start_block and not (
                        self._is_restart and _Path(filename).exists()
                    ):
                        _dataframe_to_parquet(df, metadata=metadata, filename=filename)
                    elif num_energy_rows > 0:
                        _parquet_append(
                            filename,
                            df.iloc[-num_energy_rows:],
                        )

            if not is_post_equilibration:
                self._flush_energy_components(index)

            self._flush_ghost_residues(index)

        except Exception as e:
            return index, e

        return index, None

    def _join_trajectory_chunks(self, chunks, filename, append=False):
        """
        Join the trajectory chunks, in order, into the final trajectory, then
        remove them. The first frame is saved after one 'frame_frequency', and
        the rest follow at the same interval.

        Parameters
        ----------

        chunks: list of str
            The DCD files to join, in order.

        filename: str
            The final trajectory file.

        append: bool
            Whether to add the chunks to the end of an existing final
            trajectory, e.g. on a restart.
        """
        from os import replace as _replace

        from sire.legacy.IO import DCD as _DCD

        path = _Path(filename)
        if append and path.exists() and path.stat().st_size > 0:
            inputs = [filename] + chunks
        else:
            inputs = chunks

        # Write to a temporary file, so a failure can't leave a partial
        # trajectory for a restart to build on.
        temp_filename = f"{filename}.tmp"
        try:
            _DCD.concatenate(
                inputs,
                temp_filename,
                self._config.frame_frequency,
                self._config.frame_frequency,
            )
        except Exception:
            _Path(temp_filename).unlink(missing_ok=True)
            raise
        _replace(temp_filename, filename)

        for chunk in chunks:
            _Path(chunk).unlink()

    def _write_checkpoint_system(self, system, index, context=None, gcmc_sampler=None):
        """
        Write the system state to the checkpoint file.

        Subclasses may override this to store state differently, e.g. repex
        records the simulation time in the dynamics cache pickle instead of
        streaming a per-replica file.

        Parameters
        ----------

        system: :class: `System <sire.system.System>`
            The committed system to checkpoint.

        index: int
            The index of the lambda window.

        context: openmm.Context, optional
            The OpenMM context. Unused in the base implementation.

        gcmc_sampler: GCMCSampler, optional
            The GCMC sampler. Unused in the base implementation.
        """
        lam = self._lambda_values[index]
        system.set_property("config", self._config.as_dict(sire_compatible=True))
        system.set_property("lambda", lam)
        system.delete_all_frames()
        _sr.stream.save(system, self._filenames[index]["checkpoint"])

    @staticmethod
    def _find_virtual_sites(system):
        """
        Find the molecules with virtual sites. OpenMM adds a molecule's
        virtual sites as particles after its atoms, so every virtual site in
        an earlier molecule moves the particles of later ones along.

        Parameters
        ----------

        system: :class: `System <sire.system.System>`
            The system, as written to the end-state topologies.

        Returns
        -------

        virtual_sites: numpy.ndarray
            An integer array with a row of [first atom index, number of
            virtual sites] for each molecule that has any.
        """
        import numpy as _np

        atoms = system.atoms()
        try:
            sites = [
                [
                    atoms.find(mol.atoms()[0]),
                    mol.property("n_virtual_sites").as_integer(),
                ]
                for mol in system.molecules("property n_virtual_sites")
            ]
        except KeyError:
            sites = []
        return _np.array(sites, dtype=_np.int64).reshape(-1, 2)

    @staticmethod
    def _is_legacy_gcmc_stats(stats):
        """
        Whether GCMC statistics are in the format used before a sampler could
        be re-used across lambda values.

        Those were a flat dictionary of counters for a single lambda value,
        rather than a dictionary of counters keyed by lambda value.

        Parameters
        ----------

        stats: dict
            The GCMC sampling statistics.

        Returns
        -------

        bool
            Whether the statistics are in the old format.
        """
        return isinstance(stats, dict) and "num_moves" in stats

    @staticmethod
    def _convert_legacy_gcmc_stats(stats, lambda_value):
        """
        Convert GCMC statistics from the old format to the current one.

        Parameters
        ----------

        stats: dict
            A flat dictionary of counters, for a single lambda value.

        lambda_value: float
            The lambda value that the statistics belong to.

        Returns
        -------

        dict
            The statistics, keyed by lambda value.
        """
        from loch import GCMCSampler as _GCMCSampler

        return {_GCMCSampler.stats_key(lambda_value): dict(stats)}

    def _backup_checkpoint(self, index):
        """
        Create a backup of the previous checkpoint files.

        Parameters
        ----------

        index : int
            The index of the window or replica.

        error: Exception
            The exception raised during the backup, if any.
        """

        try:
            # Backup the existing checkpoint file, if it exists.
            path = _Path(self._filenames[index]["checkpoint"])
            if path.exists() and path.stat().st_size > 0:
                _copyfile(
                    self._filenames[index]["checkpoint"],
                    str(self._filenames[index]["checkpoint"]) + ".bak",
                )
        except Exception as e:
            return index, e

        try:
            # Backup the existing compact numpy checkpoint file, if it exists.
            path = _Path(self._filenames[index]["checkpoint_state"])
            if path.exists() and path.stat().st_size > 0:
                _copyfile(
                    self._filenames[index]["checkpoint_state"],
                    str(self._filenames[index]["checkpoint_state"]) + ".bak",
                )
            traj_filename = self._filenames[index]["trajectory"]
        except Exception as e:
            return index, e

        try:
            # Backup the existing energy trajectory file, if it exists.
            path = _Path(self._filenames[index]["energy_traj"])
            if path.exists() and path.stat().st_size > 0:
                _copyfile(
                    self._filenames[index]["energy_traj"],
                    str(self._filenames[index]["energy_traj"]) + ".bak",
                )
        except Exception as e:
            return index, e

        try:
            # Backup the existing energy components file, if it exists.
            path = _Path(self._filenames[index]["energy_components"])
            if path.exists() and path.stat().st_size > 0:
                _copyfile(
                    self._filenames[index]["energy_components"],
                    str(self._filenames[index]["energy_components"]) + ".bak",
                )
        except Exception as e:
            return index, e

        return index, None

    def _save_energy_components(self, index, context, time_ns):
        """
        Internal function to record the energy components for each force group.
        Rows are buffered and written to the Parquet file by
        _flush_energy_components() at checkpoint time, so that the file is only
        rewritten once per checkpoint and stays consistent with the other
        checkpoint files.

        Parameters
        ----------

        index : int
            The index of the window or replica.

        context : openmm.Context
            The current OpenMM context.

        time_ns : float
            The current simulation time in nanoseconds.
        """

        import openmm
        import pyarrow.parquet as _pq_local

        filepath = self._filenames[index]["energy_components"]

        # Lazy-initialise the last saved time for restart deduplication.
        # On the first call for this window, read the existing file (if any)
        # to find the maximum time already written.
        if index not in self._last_ec_time:
            path = _Path(filepath)
            if path.exists() and path.stat().st_size > 0:
                existing = _pq_local.read_table(filepath).to_pandas()
                self._last_ec_time[index] = float(existing["time"].max())
            else:
                self._last_ec_time[index] = -1.0

        # Skip rows that have already been written (restart deduplication).
        if time_ns <= self._last_ec_time[index]:
            return

        if index not in self._integration_groups:
            self._integration_groups[index] = (
                context.getIntegrator().getIntegrationForceGroups()
            )
        integration_groups = self._integration_groups[index]

        # Use the named force groups already assigned by sire_to_openmm_system,
        # sorted alphabetically for a consistent column order across runs.
        # Skip any group not actually used for integration.
        energies = {}
        for name, grp in sorted(context._force_group_map.items()):
            if not integration_groups & (1 << grp):
                continue
            state = context.getState(getEnergy=True, groups=(1 << grp))
            energies[name] = state.getPotentialEnergy().value_in_unit(
                openmm.unit.kilocalories_per_mole
            )

        rows = self._ec_rows.setdefault(index, [])
        rows.append({"time": round(time_ns, 6)} | energies)
        self._last_ec_time[index] = time_ns

        # Bound the memory used when checkpoints are rare or disabled.
        if len(rows) >= self._max_ec_rows:
            self._flush_energy_components(index)

    def _flush_energy_components(self, index):
        """
        Write the energy components buffered by _save_energy_components() to
        the Parquet file for a window.

        Parameters
        ----------

        index : int
            The index of the window or replica.
        """

        import json as _json
        import pandas as _pd
        import pyarrow as _pa
        import pyarrow.parquet as _pq_local

        rows = self._ec_rows.pop(index, [])
        if not rows:
            return

        filepath = self._filenames[index]["energy_components"]
        df = _pd.DataFrame(rows)

        path = _Path(filepath)
        if path.exists() and path.stat().st_size > 0:
            _parquet_append(filepath, df)
        else:
            # First write: embed units as schema metadata under the "somd2" key,
            # consistent with how the energy trajectory parquet files are written.
            table = _pa.Table.from_pandas(df)
            meta = _json.dumps(
                {"time_units": "ns", "energy_units": "kcal/mol"}
            ).encode()
            table = table.replace_schema_metadata(
                {b"somd2": meta, **table.schema.metadata}
            )
            _pq_local.write_table(table, filepath)

    def _is_gcmc_topology_due(self, is_final_block):
        """
        Whether the GCMC topologies are due to be saved. They are saved at the
        first checkpoint of each run, and the final one for the final
        coordinates in the PDB files.

        Parameters
        ----------

        is_final_block: bool
            Whether this is the final block of the simulation.

        Returns
        -------

        bool
            Whether the topologies are due.
        """
        return self._config.gcmc and (is_final_block or not self._gcmc_topology_saved)

    def _save_gcmc_topology(self, system):
        """
        Save the end-state topologies, including the additional waters used for
        GCMC insertion moves, in AMBER and PDB format.

        Parameters
        ----------

        system : :class: `System <sr.system.System>`
            The system being simulated.
        """
        mols0 = _sr.morph.link_to_reference(system)
        mols1 = _sr.morph.link_to_perturbed(system)

        for mols, topology in (
            (mols0, self._filenames["topology0"]),
            (mols1, self._filenames["topology1"]),
        ):
            _sr.save(mols, topology)
            _sr.save(mols, topology.replace(".prm7", ".pdb"))

        self._gcmc_topology_saved = True

    def _save_ghost_residues(self, index, gcmc_sampler):
        """
        Record the current GCMC ghost residue indices for a window. This must
        be called at the point the matching trajectory frame is taken. The
        lines are written by _flush_ghost_residues() at checkpoint time, along
        with the frames.

        Parameters
        ----------

        index : int
            The index of the window or replica.

        gcmc_sampler : loch.GCMCSampler
            The GCMC sampler for the window.
        """
        ghost_residues = gcmc_sampler.ghost_residues()
        self._ghost_rows.setdefault(index, []).append(
            f"{', '.join([str(x) for x in ghost_residues])}\n"
        )

    def _flush_ghost_residues(self, index):
        """
        Append the GCMC ghost residue lines buffered by _save_ghost_residues()
        to the ghost residue file for a window.

        Parameters
        ----------

        index : int
            The index of the window or replica.
        """
        rows = self._ghost_rows.pop(index, [])
        if not rows:
            return

        with open(self._filenames[index]["gcmc_ghosts"], "a") as f:
            f.writelines(rows)

    def _restore_backup_files(self):
        """
        Restore backup files in the working directory.
        """

        # Find all files with a .bak extension in the working directory.
        backup_files = _glob(str(self._config.output_directory / "*.bak"))

        # Strip the .bak extension and copy to the original file name.
        for file in backup_files:
            path = _Path(file)
            new_path = _Path(str(path)[:-4])
            try:
                _copyfile(file, new_path)
            except Exception as e:
                msg = f"Unable to restore backup file {file}: {str(e)}"
                _logger.error(msg)
                raise IOError(msg)

    def _cleanup(self):
        """
        Clean up backup files from the working directory.
        """

        # Find all files with a .bak extension in the working directory.
        backup_files = _glob(str(self._config.output_directory / "*.bak"))

        for file in backup_files:
            path = _Path(file)
            try:
                path.unlink()
            except Exception as e:
                _logger.warning(f"Unable to delete backup file {file}: {str(e)}")
