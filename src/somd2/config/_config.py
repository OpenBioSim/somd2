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

"""
Configuration class for SOMD2 runner.
"""

__all__ = ["Config"]


from typing import Iterable as _Iterable
from openmm import Platform as _Platform
from pathlib import Path as _Path

import sire as _sr

from somd2 import _logger

# List of supported Sire platforms.
_sire_platforms = _sr.options.Platform.options()

# List of registered OpenMM platforms.
_omm_platforms = [
    _Platform.getPlatform(x).getName().lower()
    for x in range(0, _Platform.getNumPlatforms())
]

# List of available and supported platforms.
_platforms = ["auto"] + [x for x in _sire_platforms if x in _omm_platforms]


class Config:
    """
    Class for storing a SOMD2 simulation configuration.
    """

    # A dictionary of choices for options that support them. Here we inspect
    # the Sire options module to get the valid choices. This allows us to be
    # forwards compatible with new options.
    _choices = {
        "constraint": _sr.options.Constraint.options(),
        "perturbable_constraint": _sr.options.PerturbableConstraint.options(),
        "integrator": [
            x
            for x in _sr.options.Integrator.options()
            if x not in ["auto", "verlet", "leapfrog"]
        ],
        "cutoff_type": _sr.options.Cutoff.options(),
        "platform": _platforms,
        "lambda_schedule": [
            "standard_morph",
            "charge_scaled_morph",
            "ring_break_morph",
            "reverse_ring_break_morph",
            "annihilate",
            "decouple",
        ],
        "log_level": [level.lower() for level in _logger._core.levels],
        "softcore_form": ["auto", "zacharias", "taylor", "beutler"],
        "torsion_window": ["auto", "true", "false"],
        "rest2_profile": ["linear", "exponential"],
        "precision": ["single", "mixed", "double"],
        "ml_model": [
            "ani2x",
            "mace-off23-small",
            "mace-off23-medium",
            "mace-off23-large",
        ],
        "ml_embedding": ["mechanical", "electrostatic"],
    }

    # Options that advertise a set of choices, but which also accept other
    # forms, e.g. the path to a stream file. These are validated by the setter,
    # rather than by argparse.
    _open_choices = ["lambda_schedule", "ml_model"]

    # A dictionary of nargs for the various options.
    _nargs = {
        "lambda_values": "+",
        "lambda_energy": "+",
        "pme_grid": "+",
        "rest2_scale": "+",
        "restraints": "+",
        "equilibration_time": "+",
        "ghostly_kwargs": "+",
    }

    # Options that are allowed to change when a simulation is restarted.
    _restart_allowed_diffs = frozenset(
        [
            "runtime",
            "restart",
            "minimise",
            "equilibration_time",
            "equilibration_timestep",
            "equilibration_constraints",
            "chain_equilibration",
            "chain_equilibration_scale",
            "energy_frequency",
            "frame_frequency",
            "save_velocities",
            "perturbed_system",
            "platform",
            "max_threads",
            "max_gpus",
            "use_backup",
            "save_trajectories",
            "save_crash_report",
            "write_config",
            "log_level",
            "log_file",
            "overwrite",
            "timeout",
            "oversubscription_factor",
            "max_contexts",
            "adaptive_repex",
            "adaptive_mix_interval",
            "adaptive_burn_in",
            "adaptive_min_samples",
            "adaptive_rank_frequency",
            "restraint_search_time",
            "restraint_search_frequency",
            "gcmc_batch_size",
            "gcmc_num_attempts",
            "gcmc_radius_padding",
            "terminal_flip_max_mobile_atoms",
            "rest2_bonds",
            "torsion_window",
            "ml_cuda_graph",
        ]
    )

    def __init__(
        self,
        log_level="info",
        log_file="log.txt",
        runtime="1 ns",
        timestep="4 fs",
        temperature="300 K",
        pressure="1 atm",
        surface_tension=None,
        barostat_frequency=25,
        integrator="langevin_middle",
        cutoff_type="pme",
        cutoff="9 A",
        pme_tolerance=0.0001,
        pme_alpha=None,
        pme_grid=None,
        pme_spacing=None,
        tune_pme=True,
        cupotential=False,
        h_mass_factor=1.5,
        hmr=True,
        num_lambda=11,
        lambda_values=None,
        lambda_energy=None,
        lambda_schedule="standard_morph",
        charge_scale_factor=0.2,
        torsion_window="auto",
        swap_end_states=False,
        shift_coulomb="1 A",
        shift_delta="1.5 A",
        restraints=None,
        constraint="h_bonds",
        perturbable_constraint="h_bonds_not_heavy_perturbed",
        include_constrained_energies=False,
        dynamic_constraints=True,
        ghost_modifications=True,
        ghostly_kwargs=None,
        fix_perturbable_zero_sigmas=True,
        charge_difference=None,
        coalchemical_restraint_dist=None,
        com_reset_frequency=10,
        minimise=True,
        minimisation_constraints=False,
        minimisation_errors=False,
        equilibration_time="0 ps",
        equilibration_timestep="2 fs",
        equilibration_constraints=True,
        chain_equilibration=False,
        chain_equilibration_scale=0.25,
        energy_frequency="1 ps",
        save_trajectories=True,
        frame_frequency="100 ps",
        save_velocities=False,
        checkpoint_frequency="100 ps",
        num_checkpoint_workers=None,
        num_energy_neighbours=None,
        null_energy="1e6 kcal/mol",
        platform="auto",
        precision="single",
        max_threads=None,
        max_gpus=None,
        max_sire_threads=None,
        opencl_platform_index=0,
        oversubscription_factor=1,
        replica_exchange=False,
        max_contexts=None,
        update_constraints=True,
        constraint_lambda_index=0,
        adaptive_repex=False,
        adaptive_mix_interval=4,
        adaptive_burn_in="500 ps",
        adaptive_min_samples=50,
        adaptive_rank_frequency=None,
        randomise_velocities=False,
        perturbed_system=None,
        terminal_flip_frequency=None,
        terminal_flip_angle=None,
        terminal_flip_max_mobile_atoms=None,
        gcmc=False,
        gcmc_frequency=None,
        gcmc_selection="auto",
        gcmc_excess_chemical_potential="-6.09 kcal/mol",
        gcmc_standard_volume="30.543 A^3",
        gcmc_num_waters="auto",
        gcmc_radius="auto",
        gcmc_radius_padding="5 A",
        gcmc_bulk_sampling_probability=0.1,
        gcmc_tolerance=0.0,
        gcmc_batch_size=1000,
        gcmc_num_attempts=10000,
        use_dispersion_correction=False,
        rest2_scale=1.0,
        rest2_profile="exponential",
        rest2_selection="auto",
        rest2_bonds=2,
        softcore_form="auto",
        taylor_power=1,
        beutler_alpha=0.5,
        beutler_fix_epsilon=True,
        output_directory="output",
        restart=False,
        use_backup=False,
        write_config=True,
        overwrite=False,
        somd1_compatibility=False,
        pert_file=None,
        auto_fix_minimise=True,
        save_crash_report=False,
        save_energy_components=True,
        save_xml=False,
        page_size=None,
        timeout="300 s",
        restraint_search_time="1 ns",
        restraint_search_frequency="10 ps",
        restraint_search_receptor_selection=None,
        morse_hard_well_depth="150 kcal mol-1",
        morse_soft_well_depth="50 kcal mol-1",
        morse_soft_force_constant="125 kcal mol-1 A-2",
        ml_model=None,
        ml_emle_model=None,
        ml_selection=None,
        ml_embedding="mechanical",
        ml_cutoff="7.5 A",
        ml_switch_width=0.2,
        ml_embedding_fraction=0.1,
        ml_cuda_graph=True,
    ):
        """
        Constructor.

        Parameters
        ----------

        runtime: str
            Simulation length for each lambda window.

        timestep: str
            Integration time step.

        temperature: str
            Simulation temperature.

        pressure: str
            Simulation pressure. (Simulations will run in the NVT ensemble unless
            a pressure is specified. GCMC simulations always run in the NVT
            ensemble, so the pressure is ignored.)

        surface_tension: str
            Surface tension to use for NPT simulations with a membrane barostat.

        barostat_frequency: int
            The number of integration steps between barostat updates.

        integrator: str
            Integrator to use for simulation.

        cutoff_type: str
            Cutoff type to use for simulation.

        cutoff: str
            Non-bonded cutoff distance. Use "infinite" for no cutoff.

        pme_tolerance: float
            The Ewald error tolerance, from which OpenMM chooses the PME parameters.
            When 'tune_pme' is set, the tuned parameters are at least as accurate
            as those chosen from this tolerance.

        pme_alpha: float
            The PME splitting parameter in inverse nanometers. Requires 'pme_grid'
            or 'pme_spacing'. If not set, it is derived from the Ewald error tolerance.

        pme_grid: [int]
            The PME grid size, either a single integer or one per box vector.

        pme_spacing: str
            The maximum PME grid spacing, e.g. "0.12 nm", from which the grid size
            is calculated.

        tune_pme: bool
            Whether to tune the PME parameters for the fastest settings that are at
            least as accurate as the defaults. This only applies on the CUDA and
            OpenCL platforms, and is ignored if any of the PME options are set.

        cupotential: bool
            Whether to use NVIDIA cuPotential for the PME nonbonded interactions,
            and its Langevin middle integrator and Monte Carlo barostat when using
            the "langevin_middle" integrator. This requires the CUDA platform,
            single or mixed precision, and a version of Sire built with cuPotential
            support, and uses a fixed PME tolerance of 5e-4. It is ignored for
            simulations without a periodic space.

        h_mass_factor: float
            Factor by which to scale hydrogen masses.

        hmr: bool
            Whether to use hydrogen mass repartitioning. If False, then the masses
            of the input system will be used. This can be useful if you have
            already repartitioned the masses, or use a different repartitioning
            scheme.

        num_lambda: int
            Number of lambda windows to use.

        lambda_values: [float]
            A list of lambda values. When specified, this takes precedence over
            the 'num_lambda' option.

        lambda_energy: [float]
            A list of lambda values at which to output energy data. If not set,
            then this will be set to the same as 'lambda_values', or the values
            defined by 'num_lambda' if 'lambda_values' is not set.

        lambda_schedule: str, sire.cas.LambdaSchedule
            Lambda schedule to use for alchemical free energy simulations. This
            can be the name of one of the standard schedules, or the path to a
            Sire stream file containing a custom LambdaSchedule.

        charge_scale_factor: float
            Factor by which to scale charges for charge scaled morph.

        torsion_window: str
            Whether to change torsions and impropers over only part of each
            morph stage, so that those through an angle that becomes linear at
            one end state are at that end state's values while the angle is
            near linear. Their forces diverge as the angle's atoms become
            collinear. Valid options are "auto" (default), "true", and "false".
            "auto" applies it when a non-zero torsion or improper passes through
            such an angle, and "true" whenever an angle becomes linear.

        swap_end_states: bool
            Whether to swap the end states of the alchemical system.

        shift_coulomb : str
            The soft-core shift-coulomb parameter. This is used to soften the
            Coulomb interaction.

        shift_delta : str
            The soft-core shift-delta parameter. This is used to soften the
            Lennard-Jones interaction.

        restraints: str, sire.mm._MM.Restraints
            One or more paths to Sire stream files containing the sets of
            restraints that will be applied to the atoms during the simulation.
            A stream file may hold a single set, or a list of sets.

        constraint: str
            Constraint type to use for non-perturbable molecules.

        perturbable_constraint: str
            Constraint type to use for perturbable molecules. If None, then
            this will be set according to what is chosen for the non-perturbable
            constraint.

        include_constrained_energies: bool
            Whether to include constrained energies in the potential.

        dynamic_constraints: bool
            Whether or not to update the length of constraints of perturbable
            bonds with lambda. This defaults to True, meaning that changing
            lambda will change any constraint on a perturbable bond to equal
            to the value of r0 at that lambda value. If this is False, then
            the constraint is set based on the current length.

        ghost_modifications: bool
            Whether to modify bonded terms between ghost atoms and the physical
            system to avoid spurious coupling between the two, which can lead to
            sampling of non-physical conformations. We implement the recommended
            modifcations from https://pubs.acs.org/doi/10.1021/acs.jctc.0c01328

        ghostly_kwargs: dict
            Keyword arguments passed to ghostly when applying ghost atom
            modifications, e.g. {"k_soft": 3, "stiffen_rotamers": True}. On the
            command line, pass space-separated key=value pairs, e.g.
            --ghostly-kwargs k_soft=3 stiffen_rotamers=true. Run 'ghostly
            --help' for the available options.

        fix_perturbable_zero_sigmas: bool
            Whether to prevent LJ sigma values being perturbed to zero.

        charge_difference: int
            The charge difference between the two end states. (Perturbed minus
            reference.) If None, then alchemical ions will automatically be
            added to keep the charge constant throughout the perturbation. If
            specified, then the user defined value will take precedence. Note
            the reference used for the charge difference is the same, regardless
            of whether swap-end-states is set, i.e. the states are swapped after
            the charge difference is calculated and alchemical ions are added.

        coalchemical_restraint_dist: str
            The minimum distance at which co-alchemical ions will be kept relative
            to the centre of mass of the perturbable molecule in the system. This is
            used to keep the co-alchemical ion in the bulk, preventing it from interacting
            with the protein or ligand. If None, then no restraint will be applied.
            Only functions for charge change perturbations.

        com_reset_frequency: int
            Frequency at which to reset the centre of mass of the system.

        minimise: bool
            Whether to minimise the system before simulation.

        minimisation_constraints: bool
            Whether to use constraints during minimisation. If False, then no
            constraints will be used. If True, then the use of constraints will be
            determined based on the value of 'equilibration_constraints'.

        minimisation_errors: bool
            Whether to raise an exception if a minimisation fails to converge.

        equilibration_time: str, list(str)
            Time interval for equilibration. Only simulations starting from
            scratch will be equilibrated. This can either be a single time,
            used for all lambda windows, or a list of times, one for each
            lambda window. A window with a time of zero is not equilibrated.

        equilibration_timestep: str
            Equilibration timestep. (Can be different to simulation timestep.)

        equilibration_constraints: bool
            Whether to use constraints during equilibration. If False, then no constraints
            will be used. If True, then the values specified by 'constraint' and
            'perturbable_constraint' will be used.

        chain_equilibration: bool
            Whether to start each replica from the state of a neighbouring one
            that has already been set up, for replica exchange simulations. The
            replicas set up in the first parallel batch, which are spread across
            lambda, are minimised and equilibrated from the input system. Every
            other replica starts from the equilibrated state of the closest one
            already set up, and is equilibrated for 'chain_equilibration_scale'
            times the 'equilibration_time', without minimisation. If there is no
            equilibration, then each replica is minimised from the minimised
            state of its neighbour instead. Replicas never start from one that
            was seeded from the other end state by 'perturbed_system'.

        chain_equilibration_scale: float
            The fraction of the 'equilibration_time' for which replicas started
            from a neighbour's state are equilibrated when 'chain_equilibration'
            is True.

        energy_frequency: str
            Frequency at which to output energy data. If running using 'replica_exchange',
            then this will also be the frequency at which replica swaps are attempted.
            When performing Grand Canonical Monte Carlo (GCMC) water insertions/deletions
            via 'gcmc=True', this will also be the frequency at which GCMC moves are
            attempted unless 'gcmc_frequency' is set.

        save_trajectories: bool
            Whether to save trajectory files

        frame_frequency: str
            Frequency at which to output trajectory frames.

        save_velocities: bool
            Whether to save velocities in trajectory frames.

        checkpoint_frequency: str
            Frequency at which to save checkpoint files, should be larger than
            min(energy_frequency, frame_frequency). If zero, then no checkpointing
            will be performed.

        num_checkpoint_workers: int
            The number of parallel workers to use when checkpointing during a replica
            exchange simulation. By default, this is set to the number of concurrent
            GPU contexts, i.e. the number of GPUs multiplied by the oversubscription
            factor. The option can be used to reduce the number of workers, which
            can be useful when the system size is large, i.e. when many large
            trajectory files could be written simultaneously.

        platform: str
            Platform to run simulation on.

        precision: str
            The floating point precision to use on GPU platforms. 'single' is fastest,
            'double' is slowest, and 'mixed' computes forces in single precision but
            accumulates and integrates in double. Ignored by platforms that do not
            support it, such as CPU.

        max_threads: int
            Maximum number of CPU threads to use for simulation. (Default None, uses all available)
            Does nothing if platform is set to CUDA.

        max_gpus: int
            Maximum number of GPUs to use for simulation (Default None, uses all available.)
            Does nothing if platform is set to CPU.

        max_sire_threads: int
            Maximum number of CPU threads to use within Sire (e.g. for I/O operations).
            (Default None, divides the total available threads between the number of
            GPUs multiplied by the oversubscription factor.)

        opencl_platform_index: int
            The OpenCL platform index to use when multiple OpenCL implementations are
            available on the system.

        oversubscription_factor: int
            The number of OpenMM contexts that can be run on a single GPU at the same time.

        replica_exchange: bool
            Whether to run replica exchange simulation. Currently this can only be used when
            GPU resources are available.

        max_contexts: int
            The maximum number of OpenMM contexts to create for a replica exchange
            simulation. If None, then one context is created per replica, which is
            fastest, but limits the number of replicas to those that fit in GPU memory.
            If fewer contexts than replicas are requested, then each context is re-used
            to propagate several replicas per cycle, changing its lambda value as it
            goes. This lifts the memory limit at the cost of some performance. When
            re-using contexts, 'frame_frequency' must equal 'checkpoint_frequency'.

        update_constraints: bool
            Whether the constraints are updated when the lambda value of a context is
            changed, i.e. whether constrained bond lengths are allowed to perturb with
            lambda. This is only used when contexts are re-used across lambda values,
            i.e. when 'max_contexts' is less than the number of replicas. Updating the
            constraints is correct, but requires the OpenMM context to be reinitialised
            whenever a constrained bond length actually changes, which is slow. Set this
            to False if that overhead is significant; the constrained bond lengths are
            then frozen at those of the lambda value given by
            'constraint_lambda_index'. Note that this is distinct from
            'dynamic_constraints', which controls where the constraint lengths are
            taken from rather than whether they track lambda.

        constraint_lambda_index: int
            The index of the lambda value at which to fix the constrained bond lengths
            when 'update_constraints' is False. Every context is created at this lambda
            value, so that the constraints are the same for all replicas rather than
            depending on which context a replica is assigned to. The default of zero is
            arbitrary but consistent; a lambda schedule that perturbs bonds away from
            the end states may warrant a different choice. This is only used for
            replica exchange simulations, and only when 'max_contexts' is less than the
            number of replicas, 'update_constraints' is False, and a constrained bond
            length actually perturbs with lambda.

        adaptive_repex: bool
            Whether to concentrate sampling on the lambda windows that are slowest to
            converge in a replica exchange simulation. After a burn-in period of
            standard replica exchange, the windows are periodically ranked by the
            statistical uncertainty that they contribute to the free energy. Only the
            highest ranked ("hot") windows are propagated and exchanged every cycle,
            with the remaining windows joining in every 'adaptive_mix_interval'
            cycles. The 'runtime' is the simulation time of the hot windows, so the
            other windows are sampled for less time. Checkpoint cycles always include
            every window, and a window that misses a frame cycle saves its frame the
            next time it is propagated.

        adaptive_mix_interval: int
            The number of cycles between those that propagate and exchange every
            window when using adaptive replica exchange.

        adaptive_burn_in: str
            The simulation time of standard replica exchange to run before windows are
            first ranked when using adaptive replica exchange.

        adaptive_min_samples: int
            The minimum number of statistically independent energy samples that a
            window must have collected since the burn-in before it can stop being hot
            when using adaptive replica exchange. Windows are not ranked until each has
            collected this many samples.

        adaptive_rank_frequency: str
            How often the windows are ranked when using adaptive replica exchange.
            Ranking writes no files, so it can be more frequent than
            'checkpoint_frequency', which helps runs that checkpoint rarely. It
            must be a multiple of 'energy_frequency' of at least
            'adaptive_mix_interval' cycles. If None, then the windows are ranked
            at each checkpoint.

        randomise_velocities: bool
            Whether to randomise velocities at the start of each replica exchange cycle
            or following a terminal flip Monte Carlo move.

        perturbed_system: str
            The path to a stream file containing a Sire system for the equilibrated perturbed
            end state (lambda = 1). This is the same system as the input, but with the
            "coordinates1" property of any perturbable molecules holding the equilibrated
            coordinates for the lambda = 1 state. It is used as the starting conformation for
            the lambda windows closest to the perturbed end state when performing a replica
            exchange simulation, i.e. those with lambda > 0.5, or lambda < 0.5 when
            'swap_end_states' is True.

        terminal_flip_frequency: str
            Frequency at which to attempt terminal ring flip Monte Carlo moves. If None
            (the default), no terminal flip moves will be performed. When set, terminal
            ring groups in perturbable molecules are detected automatically using Sire's
            native connectivity. This must be a multiple of 'energy_frequency'.

        terminal_flip_angle: str
            Override the flip angle used for all terminal ring groups, e.g.
            ``"180 degrees"``. If None (the default), the angle is determined
            automatically for each group from its geometry.

        terminal_flip_max_mobile_atoms: int or None
            Maximum number of mobile atoms allowed in a terminal ring group.
            Groups with more mobile atoms than this threshold are skipped during
            detection. Defaults to None (no limit).

        gcmc: bool
            Whether to perform Grand Canonical Monte Carlo (GCMC) water insertions/deletions.
            GCMC simulations always run in the NVT ensemble.

        gcmc_frequency: str
            Frequency at which to attempt GCMC moves. If None, then this will be set to the
            same as 'energy_frequency'. This must be a multiple of 'energy_frequency'.

        gcmc_selection: str
            A sire selection string specifying the atoms that define the centre of geometry
            of the GCMC sphere. If 'auto' (the default), then the perturbed atoms are used,
            i.e. atoms whose element changes between the end states, including ghost atoms,
            and heavy atoms whose Lennard-Jones parameters change, or every atom of a
            perturbable molecule in which none do. If None, then
            GCMC moves will be attempted within the entire simulation volume.

        gcmc_excess_chemical_potential: str
            The excess chemical potential of water in kcal/mol. The default value is calibrated
            for the TIP3P water model. This can be calculated from the free energy of decoupling
            a single water molecule from bulk.

        gcmc_standard_volume: str
            The standard volume of a water molecule in A^3. The default value is calibrated
            from NPT simulation of TIP3P water.

        gcmc_num_waters: int
            The additional number of ghost water molecules to add to the system. These are
            used as placeholders for GCMC insertion moves. If 'auto' (the default), then
            this is the number of waters that fill the free volume of the GCMC sphere, i.e.
            the sphere, given 'gcmc_standard_volume', less the waters and heavy atoms already
            inside, other than atoms that vanish in either end state, plus a margin for
            fluctuations. Enough are added to cover fluctuations in the number of waters in
            the simulation box from bulk moves, which is all of them when GCMC moves are
            attempted within the entire simulation volume.

        gcmc_radius: str
            The radius of the GCMC sphere. If 'auto' (the default), then this is the largest
            distance of the 'gcmc_selection' atoms from their centre of geometry, in either
            end state, plus 'gcmc_radius_padding'. This is unused when GCMC moves are
            attempted within the entire simulation volume.

        gcmc_radius_padding: str
            The distance added to the extent of the 'gcmc_selection' atoms when
            'gcmc_radius' is 'auto'.

        gcmc_bulk_sampling_probability: float
            The probability of performing bulk GCMC moves, i.e. within the entire simulation
            box rather than the GCMC sphere. These can be used to maintain a constant bulk
            density, i.e. acting as a barostat. (This option has no affect when
            'gcmc_selection=None'.)

        gcmc_tolerance: float
            The tolerance for the GCMC acceptance probability, i.e. the minimum probability
            of acceptance for a move. This can be used to exclude low probability candidates
            that can cause instabilities or crashes for the MD engine.

        gcmc_batch_size: int
            The number of GCMC insertion and deletion trials evaluated in parallel in each
            batch. This should be tuned so that an average of about one trial is accepted
            per batch, since the rest of the batch is wasted.

        gcmc_num_attempts: int
            The total number of GCMC trials per move, which must be at least
            'gcmc_batch_size'.

        use_dispersion_correction: bool
            Whether to use the long-range dispersion correction for LJ interactions.
            When True, the correction is evaluated analytically via a CustomVolumeForce
            and cached per lambda state, avoiding expensive recomputation on every
            lambda change. Default False.

        rest2_scale: float, list(float)
            The scaling factor for Replica Exchange with Solute Tempering (REST) simulations.
            This is the factor by which the temperature of the solute is scaled with respect to
            the rest of the system. This can either be a single scaling factor, or a list of
            scale factors for each lambda window. When a single scaling factor is used, then
            the scale factor will be interpolated between a value of 1.0 in the end states,
            and the value of 'rest2_scale' in intermediate lambda = 0.5 state. When multiple
            values are used, then the number should match the number of lambda windows at which
            energies are sampled.

        rest2_profile: str
            How a single 'rest2_scale' rises from 1.0 at the end states to its value at
            lambda = 0.5: "exponential" (the default), where each step multiplies the
            scale factor by the same ratio, or "linear". The exponential profile gives a
            geometric ladder of effective temperatures, which helps sampling propagate
            between windows when a large scale factor is used. It has no effect when
            'rest2_scale' is a list.

        rest2_selection: str
            A sire selection string for atoms to include in the REST2 region in
            addition to any perturbable molecules. For example, "molidx 0 and residx 0,1,2"
            would select atoms from the first three residues of the first molecule. If 'auto'
            (the default), then the REST2 region contains the perturbed atoms, i.e. atoms
            whose element changes between the end states, including ghost atoms, and heavy
            atoms whose Lennard-Jones parameters change, any ring systems that contain
            them or are bonded to them, and the atoms within 'rest2_bonds' bonds of
            these. If None, then all atoms within perturbable molecules will be
            included in the REST2 region. When atoms within a perturbable molecule are
            included in the selection, then only those atoms will be considered as part of
            the REST2 region. This allows REST2 to be applied to protein mutations.

        rest2_bonds: int
            The number of bonds from the perturbed atoms to extend the REST2 region when
            'rest2_selection' is 'auto'. Torsions are only scaled when all four atoms are in
            the REST2 region, so the default of 2 includes the torsions about every bond to
            a perturbed atom.

        softcore_form: str
            The soft-core potential form to use for alchemical interactions. Valid
            options are "auto" (default), "zacharias", "taylor", and "beutler".
            "auto" uses "beutler" for the "annihilate" and "decouple" lambda
            schedules, and "zacharias" otherwise, including for custom schedules.
            Custom ABFE schedules should set "beutler" explicitly.

        taylor_power: int
            The power to use for the alpha term in the Taylor soft-core LJ expression,
            i.e. sig6 = sigma^6 / (alpha^m * sigma^6 + r^6). Must be between 0 and 4.
            The default is 1. Only used when softcore_form is "taylor".

        beutler_alpha: float
            The dimensionless scale factor for the r^6 shift in the Beutler soft-core
            form. Must be >= 0. The default is 0.5. Only used when softcore_form is
            "beutler".

        beutler_fix_epsilon: bool
            Whether to hold LJ epsilon fixed at its real-atom value for
            ghost-decoupling molecules when softcore_form is "beutler", so that the
            Beutler (1-alpha) prefactor provides the sole LJ decay pathway. The
            default is True. This is automatically disabled (regardless of this
            setting) for any alchemical ion added to maintain a constant charge,
            since an ion's persisting atom is a real (non-ghost) mutation and needs
            its LJ epsilon to interpolate normally rather than being held fixed.

        output_directory: str
            Path to a directory to store output files.

        restart: bool
            Whether to restart from a previous simulation using files found in 'output-directory'.

        use_backup: bool
            Whether to use backup files when restarting a simulation. If True, then
            files from the last but one checkpoint will be used, rather than the most
            recent checkpoint files. This can be useful if the most recent checkpoint
            files are corrupted, or incomplete, e.g. you are recovering from a crash.

        write_config: bool
            Whether to write the configuration options to a YAML file in the output directory.

        log_level: str
            Log level to use.

        log_file: str
            Name of log file, will be saved in output directory.

        overwrite: bool
            Whether to overwrite files in the output directory, if files are detected and
            this is false, SOMD2 will exit without overwriting.

        somd1_compatibility: bool
            Whether to run using a SOMD1 compatible perturbation.

        pert_file: str
            The path to a SOMD1 perturbation file to apply to the reference system.
            When set, this will automatically set 'somd1_compatibility' to True.

        auto_fix_minimise: bool
            Whether to attempt to automatically recover from simulation instabilities
            by minimising and restarting. Defaults to True.

        save_crash_report: bool
            Whether to save a crash report if the simulation crashes.

        save_energy_components: bool
            Whether to save per-force-group energy contributions to a Parquet file
            in the output directory. Energies are recorded at every 'energy_frequency'
            interval. When not running replica exchange, the interval is instead the
            shortest active MC frequency when running with GCMC or terminal flip moves.
            Intended for debugging purposes.

        save_xml: bool
            Whether to write an XML file for the OpenMM system to the output
            directory on startup. This can be useful for debugging or for
            use with other tools that can read OpenMM XML files.

        page_size: int
            The page size for trajectory handling in megabytes. If None, then Sire
            will automatically set the page size.

        timeout: str
            Timeout for the minimiser and file lock.

        num_energy_neighbours: int
            The number of neighbouring windows to use when computing the energy
            trajectory for the a given simulation lambda value. This can be
            used to compute energies over a subset of windows, hence reducing
            the cost of computing the energy trajectory. A value of 'null_energy'
            will be added to the energy trajectory for the windows that are
            omitted. If None, then all windows will be used.

        null_energy: str
            The energy value to use for lambda windows that are not
            being computed as part of the energy trajectory.

        restraint_search_time: str
            Length of the short pre-production trajectory used to auto-generate
            a Boresch restraint when running an ABFE simulation without a
            user-supplied restraint. Defaults to "1 ns".

        restraint_search_frequency: str
            Frame-saving frequency during the restraint-search trajectory.
            Defaults to "10 ps". Should be small enough to yield at least 50
            frames over ``restraint_search_time``.

        restraint_search_receptor_selection: str
            Sire selection string for receptor anchor atom candidates used
            during automatic Boresch restraint generation. If None, the default
            backbone selection is used (CA, C, N atoms in non-water molecules).
            Only used by the Aldeghi protocol, which is the fallback when the
            default RXRX protocol fails.

        morse_hard_well_depth: str
            The well depth of the "hard" Morse potential that replaces the
            broken bond when auto-generating restraints for a ring-breaking
            simulation.

        morse_soft_well_depth: str
            The well depth of the "soft" Morse restraint that holds the broken
            fragment in place when auto-generating restraints for a
            ring-breaking simulation.

        morse_soft_force_constant: str
            The force constant of the "soft" Morse restraint used when
            auto-generating restraints for a ring-breaking simulation.

        ml_model: str
            The ML model that replaces the force field for the intramolecular
            energy of the perturbable molecule, interpolating between the ML
            energies of its end states. This is either the name of a standard
            model ("ani2x" or "mace-off23-small/medium/large", which need
            emle-engine, and mace-torch for MACE), the path to a MACE model
            file (".model"), the path to a TorchScript EMLE model, or a
            factory, "module:function" or "file.py:function", that is called
            with the torch device and returns a model for the end states of a
            perturbable molecule. All but the factory are EMLE models, which
            are evaluated with the total charge of each end state. Requires
            the CUDA platform.

        ml_emle_model: str
            The path to the EMLE model, e.g. "model.mat", for the electrostatic
            embedding of "ani2x" or a MACE model. If None, the default EMLE
            model is used.

        ml_selection: str
            A Sire selection string for the atoms of the perturbable molecule
            that are treated with the ML model, e.g. "resnum 3 and not atomname
            N,H,C,O" for the side chain and alpha carbon of a mutated residue.
            Bonds to the rest of the molecule are capped with link atoms. If
            None, the whole molecule is used.

        ml_embedding: str
            How the ML molecule interacts electrostatically with its environment.
            With "mechanical", the MM charges are used throughout. With
            "electrostatic", stages are added to the lambda schedule that switch
            on electrostatic embedding at either end state, while the alchemical
            stages use mechanical embedding. With the "annihilate" and "decouple"
            schedules, it is only switched on at lambda = 0, since the molecule is
            decoupled from its environment at lambda = 1. Electrostatic embedding
            requires an EMLE model, or a model from a factory that returns
            embedding energies.

        ml_cutoff: str
            The cutoff for the electrostatic embedding of an EMLE model.

        ml_switch_width: float
            The width of the region over which the MM charges are switched off
            before 'ml_cutoff', as a fraction of the cutoff, for the electrostatic
            embedding of an EMLE model.

        ml_embedding_fraction: float
            The fraction of the lambda range taken by each of the stages that
            switch the electrostatic embedding off and on, with "electrostatic"
            embedding. The alchemical stages take the rest.

        ml_cuda_graph: bool
            Whether to capture the ML model in a CUDA graph. If the model can't
            be captured, a warning is raised and it runs without a graph.
        """

        # Setup logger before doing anything else
        self.log_level = log_level
        self.log_file = log_file
        self.output_directory = output_directory

        self.runtime = runtime
        self.temperature = temperature
        self.pressure = pressure
        self.surface_tension = surface_tension
        self.barostat_frequency = barostat_frequency
        self.integrator = integrator
        self.cutoff_type = cutoff_type
        self.cutoff = cutoff
        self.pme_tolerance = pme_tolerance
        self.pme_alpha = pme_alpha
        self.pme_grid = pme_grid
        self.pme_spacing = pme_spacing
        self.tune_pme = tune_pme
        self.cupotential = cupotential
        self.h_mass_factor = h_mass_factor
        self.hmr = hmr
        self.timestep = timestep
        self.num_lambda = num_lambda
        self.lambda_values = lambda_values
        self.lambda_energy = lambda_energy
        self.charge_scale_factor = charge_scale_factor
        self.torsion_window = torsion_window
        self.swap_end_states = swap_end_states
        self.shift_coulomb = shift_coulomb
        self.shift_delta = shift_delta
        self.restraints = restraints
        self.constraint = constraint
        self.perturbable_constraint = perturbable_constraint
        self.include_constrained_energies = include_constrained_energies
        self.dynamic_constraints = dynamic_constraints
        self.ghost_modifications = ghost_modifications
        self.ghostly_kwargs = ghostly_kwargs
        self.fix_perturbable_zero_sigmas = fix_perturbable_zero_sigmas
        self.charge_difference = charge_difference
        self.coalchemical_restraint_dist = coalchemical_restraint_dist
        self.com_reset_frequency = com_reset_frequency
        self.minimise = minimise
        self.minimisation_constraints = minimisation_constraints
        self.minimisation_errors = minimisation_errors
        self.equilibration_time = equilibration_time
        self.equilibration_timestep = equilibration_timestep
        self.equilibration_constraints = equilibration_constraints
        self.chain_equilibration = chain_equilibration
        self.chain_equilibration_scale = chain_equilibration_scale
        self.energy_frequency = energy_frequency
        self.save_trajectories = save_trajectories
        self.frame_frequency = frame_frequency
        self.save_velocities = save_velocities
        self.checkpoint_frequency = checkpoint_frequency
        self.num_checkpoint_workers = num_checkpoint_workers
        self.platform = platform
        self.precision = precision
        self.max_threads = max_threads
        self.max_gpus = max_gpus
        self.max_sire_threads = max_sire_threads
        self.opencl_platform_index = opencl_platform_index
        self.oversubscription_factor = oversubscription_factor
        self.replica_exchange = replica_exchange
        self.max_contexts = max_contexts
        self.update_constraints = update_constraints
        self.constraint_lambda_index = constraint_lambda_index
        self.adaptive_repex = adaptive_repex
        self.adaptive_mix_interval = adaptive_mix_interval
        self.adaptive_burn_in = adaptive_burn_in
        self.adaptive_min_samples = adaptive_min_samples
        self.adaptive_rank_frequency = adaptive_rank_frequency
        self.randomise_velocities = randomise_velocities
        self.perturbed_system = perturbed_system
        self.terminal_flip_frequency = terminal_flip_frequency
        self.terminal_flip_angle = terminal_flip_angle
        self.terminal_flip_max_mobile_atoms = terminal_flip_max_mobile_atoms
        self.gcmc = gcmc
        self.gcmc_frequency = gcmc_frequency
        self.gcmc_selection = gcmc_selection
        self.gcmc_excess_chemical_potential = gcmc_excess_chemical_potential
        self.gcmc_standard_volume = gcmc_standard_volume
        self.gcmc_num_waters = gcmc_num_waters
        self.gcmc_radius = gcmc_radius
        self.gcmc_radius_padding = gcmc_radius_padding
        self.gcmc_bulk_sampling_probability = gcmc_bulk_sampling_probability
        self.gcmc_tolerance = gcmc_tolerance
        self.gcmc_batch_size = gcmc_batch_size
        self.gcmc_num_attempts = gcmc_num_attempts
        self.use_dispersion_correction = use_dispersion_correction
        self.rest2_scale = rest2_scale
        self.rest2_profile = rest2_profile
        self.rest2_selection = rest2_selection
        self.rest2_bonds = rest2_bonds
        self.restart = restart
        self.use_backup = use_backup
        self.softcore_form = softcore_form
        self.taylor_power = taylor_power
        self.beutler_alpha = beutler_alpha
        self.beutler_fix_epsilon = beutler_fix_epsilon
        self.lambda_schedule = lambda_schedule
        self.somd1_compatibility = somd1_compatibility
        self.pert_file = pert_file
        self.auto_fix_minimise = auto_fix_minimise
        self.save_crash_report = save_crash_report
        self.save_energy_components = save_energy_components
        self.save_xml = save_xml
        self.timeout = timeout
        self.num_energy_neighbours = num_energy_neighbours
        self.null_energy = null_energy
        self.page_size = page_size
        self.restraint_search_time = restraint_search_time
        self.restraint_search_frequency = restraint_search_frequency
        self.restraint_search_receptor_selection = restraint_search_receptor_selection
        self.morse_hard_well_depth = morse_hard_well_depth
        self.morse_soft_well_depth = morse_soft_well_depth
        self.morse_soft_force_constant = morse_soft_force_constant
        self.ml_model = ml_model
        self.ml_emle_model = ml_emle_model
        self.ml_selection = ml_selection
        self.ml_embedding = ml_embedding
        self.ml_cutoff = ml_cutoff
        self.ml_switch_width = ml_switch_width
        self.ml_embedding_fraction = ml_embedding_fraction
        self.ml_cuda_graph = ml_cuda_graph
        self.write_config = write_config
        self.overwrite = overwrite

    def __str__(self):
        """Return a string representation of this object."""

        # Get a dictionary representation of the object.
        d = self.as_dict()

        # Initialise the string.
        string = "Config("

        for k, v in d.items():
            if isinstance(v, str):
                string += f"{k.replace('', '')}='{v}', "
            else:
                string += f"{k.replace('', '')}={v}, "

        # Remove the trailing comma and space.
        string = string[:-2]

        # Close the string.
        string += ")"

        return string

    def __repr__(self):
        """Return a string representation of this object."""
        return self.__str__()

    def __eq__(self, other):
        """Equality operator."""
        return self.as_dict() == other.as_dict()

    @staticmethod
    def from_yaml(path):
        """
        Create a Config object from a YAML file.

        Parameters
        ----------

        path: str
            Path to YAML file.
        """

        from ..io import yaml_to_dict as _yaml_to_dict

        d = _yaml_to_dict(path)

        # Recorded by a runner, rather than set by the user.
        d.pop("torsion_windows", None)

        return Config(**d)

    def as_dict(self, sire_compatible=False):
        """Convert config object to dictionary

        Parameters
        ----------
        sire_compatible: bool
            Whether to convert to a dictionary compatible with Sire,
            this simply converts any options with a value of None to a
            boolean with the value False.
        """
        from pathlib import Path as _Path

        from sire.cas import LambdaSchedule as _LambdaSchedule

        d = {}
        for attr, value in self.__dict__.items():
            if attr.startswith("_extra") or attr.startswith("extra"):
                continue
            attr_l = attr[1:]
            if isinstance(value, _Path):
                d[attr_l] = str(value)
            else:
                try:
                    d[attr_l] = value.to_string()
                except AttributeError:
                    d[attr_l] = value
            if value is None and sire_compatible:
                d[attr_l] = False

        # Don't include lambda_schedule_name or perturbed_system_file in the dictionary,
        # since these are just helper attributes.
        d.pop("lambda_schedule_name", None)
        d.pop("perturbed_system_file", None)

        # Record the form that is used, so that restarts compare like with like.
        d["softcore_form"] = self.softcore_form

        # Handle the lambda schedule separately so that we can use simplified
        # keyword options.

        # A keyword exists for this lambda schedule.
        if self._lambda_schedule_name is not None:
            d["lambda_schedule"] = self._lambda_schedule_name
        # Try to match the lambda schedule to a known schedule, if not then convert to hex.
        else:
            if self.lambda_schedule == _LambdaSchedule.standard_morph():
                d["lambda_schedule"] = "standard_morph"
            elif self.lambda_schedule == _LambdaSchedule.charge_scaled_morph(
                self._charge_scale_factor
            ):
                d["lambda_schedule"] = "charge_scaled_morph"
            else:
                d["lambda_schedule"] = self._to_hex(self.lambda_schedule)

        if isinstance(self.equilibration_time, list):
            d["equilibration_time"] = [t.to_string() for t in self.equilibration_time]

        # Serialise restraints.
        if self.restraints is not None:
            d["restraints"] = [self._to_hex(restraint) for restraint in self.restraints]

        # Store the ghostly options as a string within the checkpoint config property.
        if sire_compatible:
            import json as _json

            d["ghostly_kwargs"] = _json.dumps(self.ghostly_kwargs, sort_keys=True)

        # Use the path for the perturbed_system option, since the system
        # isn't serializable.
        if (
            self.perturbed_system is not None
            and self._perturbed_system_file is not None
        ):
            d["perturbed_system"] = str(self._perturbed_system_file)

        return d

    @property
    def runtime(self):
        return self._runtime

    @runtime.setter
    def runtime(self, runtime):
        if not isinstance(runtime, str):
            raise TypeError("'runtime' must be of type 'str'")

        from sire.units import picosecond

        try:
            t = _sr.u(runtime)
        except:
            raise ValueError(
                f"Unable to parse 'runtime' as a Sire GeneralUnit: {runtime}"
            )

        if t.value() != 0 and not t.has_same_units(picosecond):
            raise ValueError("'runtime' units are invalid.")

        if t.value() == 0:
            _logger.warning(
                "Runtime is zero - simulation will not run. Set 'runtime' to a non-zero value."
            )

        self._runtime = t

    @property
    def temperature(self):
        return self._temperature

    @temperature.setter
    def temperature(self, temperature):
        if not isinstance(temperature, str):
            raise TypeError("'temperature' must be of type 'str'")

        from sire.units import kelvin

        try:
            t = _sr.u(temperature)
        except:
            raise ValueError(
                f"Unable to parse 'temperature' as a Sire GeneralUnit: {temperature}"
            )

        if not t.has_same_units(kelvin):
            raise ValueError("'temperature' units are invalid.")

        self._temperature = t

    @property
    def pressure(self):
        return self._pressure

    @pressure.setter
    def pressure(self, pressure):
        if pressure is not None and not isinstance(pressure, str):
            raise TypeError("'pressure' must be of type 'str'")

        from sire.units import atm

        if pressure is not None:
            try:
                p = _sr.u(pressure)
            except:
                # Handle special case of pressure = "none"
                if pressure.lower().replace(" ", "") == "none":
                    self._pressure = None
                    return
                raise ValueError(
                    f"Unable to parse 'pressure' as a Sire GeneralUnit: {pressure}"
                )
            if not p.has_same_units(atm):
                raise ValueError("'pressure' units are invalid.")

            self._pressure = p

        else:
            self._pressure = pressure

    @property
    def barostat_frequency(self):
        return self._barostat_frequency

    @barostat_frequency.setter
    def barostat_frequency(self, barostat_frequency):
        if not isinstance(barostat_frequency, int):
            raise TypeError("'barostat_frequency' must be of type 'int'")

        if barostat_frequency <= 0:
            raise ValueError("'barostat_frequency' must be a positive integer")

        self._barostat_frequency = barostat_frequency

    @property
    def surface_tension(self):
        return self._surface_tension

    @surface_tension.setter
    def surface_tension(self, surface_tension):
        if surface_tension is not None and not isinstance(surface_tension, str):
            raise TypeError("'surface_tension' must be of type 'str'")

        from sire.units import atm, angstrom

        if surface_tension is not None:
            try:
                st = _sr.u(surface_tension)
            except:
                raise ValueError(
                    f"Unable to parse 'surface_tension' as a Sire GeneralUnit: {surface_tension}"
                )
            # Make sure we can handle a value of zero.
            if st == 0:
                st = 0 * atm * angstrom
            elif not st.has_same_units(atm * angstrom):
                raise ValueError("'surface_tension' units are invalid.")

            self._surface_tension = st

        else:
            self._surface_tension = surface_tension

    @property
    def integrator(self):
        return self._integrator

    @integrator.setter
    def integrator(self, integrator):
        if not isinstance(integrator, str):
            raise TypeError("'integrator' must be of type 'str'")
        integrator = integrator.lower().replace(" ", "")
        if integrator not in self._choices["integrator"]:
            raise ValueError(
                f"Integrator not recognised. Valid integrators are: {', '.join(self._choices['integrator'])}"
            )
        self._integrator = integrator

    @property
    def cutoff_type(self):
        return self._cutoff_type

    @cutoff_type.setter
    def cutoff_type(self, cutoff_type):
        if not isinstance(cutoff_type, str):
            raise TypeError("'cutoff_type' must be of type 'str'")
        cutoff_type = cutoff_type.lower().replace(" ", "")
        if cutoff_type not in self._choices["cutoff_type"]:
            raise ValueError(
                f"Cutoff type not recognised. Valid cutoff types are: {', '.join(self._choices['cutoff_type'])}"
            )
        self._cutoff_type = cutoff_type

    @property
    def cutoff(self):
        return self._cutoff

    @cutoff.setter
    def cutoff(self, cutoff):
        if not isinstance(cutoff, str):
            raise TypeError("'cutoff' must be of type 'str'")

        from sire.units import angstrom

        if cutoff is not None:
            # Handle special case of cutoff = "infinite"
            if cutoff.lower().replace(" ", "") == "infinite":
                self._cutoff = "infinite"
            else:
                try:
                    c = _sr.u(cutoff)
                except:
                    raise ValueError(
                        f"Unable to parse 'cutoff' as a Sire GeneralUnit: {cutoff}"
                    )
                if not c.has_same_units(angstrom):
                    raise ValueError("'cutoff' units are invalid.")

                self._cutoff = c

        else:
            self._cutoff = cutoff

    @property
    def pme_tolerance(self):
        return self._pme_tolerance

    @pme_tolerance.setter
    def pme_tolerance(self, pme_tolerance):
        try:
            pme_tolerance = float(pme_tolerance)
        except Exception:
            raise ValueError("'pme_tolerance' must be a float")
        if not 0 < pme_tolerance < 1:
            raise ValueError("'pme_tolerance' must be between 0 and 1")
        self._pme_tolerance = pme_tolerance

    @property
    def pme_alpha(self):
        return self._pme_alpha

    @pme_alpha.setter
    def pme_alpha(self, pme_alpha):
        if pme_alpha is not None:
            try:
                pme_alpha = float(pme_alpha)
            except Exception:
                raise ValueError("'pme_alpha' must be a float")
            if pme_alpha <= 0:
                raise ValueError("'pme_alpha' must be positive")
        self._pme_alpha = pme_alpha

    @property
    def pme_grid(self):
        return self._pme_grid

    @pme_grid.setter
    def pme_grid(self, pme_grid):
        if pme_grid is not None:
            if not isinstance(pme_grid, _Iterable) or isinstance(pme_grid, str):
                pme_grid = [pme_grid]
            try:
                pme_grid = [int(x) for x in pme_grid]
            except Exception:
                raise ValueError("'pme_grid' must be an integer or a list of integers")
            if len(pme_grid) not in [1, 3]:
                raise ValueError("'pme_grid' must have one or three values")
            if any(x < 6 for x in pme_grid):
                raise ValueError("Each 'pme_grid' value must be at least 6")
        self._pme_grid = pme_grid

    @property
    def pme_spacing(self):
        return self._pme_spacing

    @pme_spacing.setter
    def pme_spacing(self, pme_spacing):
        if pme_spacing is not None:
            if not isinstance(pme_spacing, str):
                raise TypeError("'pme_spacing' must be of type 'str'")

            from sire.units import angstrom

            try:
                s = _sr.u(pme_spacing)
            except:
                raise ValueError(
                    f"Unable to parse 'pme_spacing' as a Sire GeneralUnit: {pme_spacing}"
                )
            if not s.has_same_units(angstrom):
                raise ValueError("'pme_spacing' units are invalid.")

            pme_spacing = s

        self._pme_spacing = pme_spacing

    @property
    def tune_pme(self):
        return self._tune_pme

    @tune_pme.setter
    def tune_pme(self, tune_pme):
        if not isinstance(tune_pme, bool):
            raise ValueError("'tune_pme' must be of type 'bool'")
        self._tune_pme = tune_pme

    @property
    def cupotential(self):
        return self._cupotential

    @cupotential.setter
    def cupotential(self, cupotential):
        if not isinstance(cupotential, bool):
            raise ValueError("'cupotential' must be of type 'bool'")
        self._cupotential = cupotential

    @property
    def h_mass_factor(self):
        return self._h_mass_factor

    @h_mass_factor.setter
    def h_mass_factor(self, h_mass_factor):
        if not isinstance(h_mass_factor, float):
            try:
                h_mass_factor = float(h_mass_factor)
            except Exception:
                raise ValueError("'h_mass_factor' must be a float")
        if h_mass_factor < 1.0:
            _logger.warning(
                "Requested hydrogen mass repartitioning factor is less than 1.0. "
                "This will result in a reduction of the mass of hydrogen atoms, "
                "and will likely lead to undesired simulation behaviour."
            )
        if h_mass_factor > 3.0:
            raise ValueError(
                "Requested hydrogen mass repartitioning factor is greater than 3.0. "
                "Above this value, heavy atoms bonded to multiple hydrogens can have "
                "their mass reduced below the 3.5 g/mol threshold used for hydrogen "
                "detection in the OpenMM conversion layer, causing hydrogen bonds not "
                "to be constrained."
            )
        self._h_mass_factor = h_mass_factor

    @property
    def hmr(self):
        return self._hmr

    @hmr.setter
    def hmr(self, hmr):
        if not isinstance(hmr, bool):
            raise ValueError("'hmr' must be of type 'bool'")
        self._hmr = hmr

    @property
    def timestep(self):
        return self._timestep

    @timestep.setter
    def timestep(self, timestep):
        if not isinstance(timestep, str):
            raise TypeError("'timestep' must be of type 'str'")

        from sire.units import femtosecond

        try:
            t = _sr.u(timestep)
        except:
            raise ValueError(
                f"Unable to parse 'timestep' as a Sire GeneralUnit: {timestep}"
            )

        if t.value() != 0 and not t.has_same_units(femtosecond):
            raise ValueError("'timestep' units are invalid.")

        if t.value() == 0:
            _logger.warning(
                "Timestep is zero - simulation will not run. Set 'timestep' to a non-zero value."
            )

        if t > _sr.u("2fs") and self.h_mass_factor <= 1.0:
            _logger.warning("Timestep is large - consider repartitioning hydrogen mass")
        self._timestep = t

    @property
    def num_lambda(self):
        return self._num_lambda

    @num_lambda.setter
    def num_lambda(self, num_lambda):
        if num_lambda is not None:
            if not isinstance(num_lambda, int):
                raise ValueError("'num_lambda' must be an integer")
        self._num_lambda = num_lambda

    @property
    def lambda_values(self):
        return self._lambda_values

    @lambda_values.setter
    def lambda_values(self, lambda_values):
        if lambda_values is not None:
            if not isinstance(lambda_values, _Iterable):
                raise ValueError("'lambda_values' must be an iterable")
            try:
                lambda_values = [float(x) for x in lambda_values]
            except:
                raise ValueError("'lambda_values' must be an iterable of floats")

            if not all(0 <= x <= 1 for x in lambda_values):
                raise ValueError(
                    "All entries in 'lambda_values' must be between 0 and 1"
                )

            # Round to 5dp.
            lambda_values = [round(x, 5) for x in lambda_values]

            self._num_lambda = len(lambda_values)

        self._lambda_values = lambda_values

    @property
    def lambda_energy(self):
        return self._lambda_energy

    @lambda_energy.setter
    def lambda_energy(self, lambda_energy):
        if lambda_energy is not None:
            if not isinstance(lambda_energy, _Iterable):
                raise ValueError("'lambda_energy' must be an iterable")
            try:
                lambda_energy = [float(x) for x in lambda_energy]
            except:
                raise ValueError("'lambda_energy' must be an iterable of floats")

            if not all(0 <= x <= 1 for x in lambda_energy):
                raise ValueError(
                    "All entries in 'lambda_energy' must be between 0 and 1"
                )

            # Round to 5dp.
            lambda_energy = [round(x, 5) for x in lambda_energy]

        self._lambda_energy = lambda_energy

    @property
    def lambda_schedule(self):
        if self._lambda_schedule is None:
            return self._build_deferred_schedule()
        return self._lambda_schedule

    @lambda_schedule.setter
    def lambda_schedule(self, lambda_schedule):
        from sire.cas import LambdaSchedule as _LambdaSchedule

        if lambda_schedule is not None:
            if not isinstance(lambda_schedule, (str, _LambdaSchedule)):
                raise ValueError(
                    "'lambda_schedule' must be of type 'str' or 'LambdaSchedule' object"
                )
            if isinstance(lambda_schedule, str):
                # Strip whitespace. The keyword comparison is made against a
                # lower case copy, since the string may also be a path, which
                # is case sensitive.
                lambda_schedule = lambda_schedule.strip()
                keyword = lambda_schedule.lower()
                if keyword == "standard_morph":
                    self._lambda_schedule = _LambdaSchedule.standard_morph()
                    self._lambda_schedule_name = "standard_morph"
                elif keyword == "charge_scaled_morph":
                    self._lambda_schedule = _LambdaSchedule.charge_scaled_morph(
                        self._charge_scale_factor
                    )
                    self._lambda_schedule_name = "charge_scaled_morph"
                elif keyword == "ring_break_morph":
                    from .._utils._schedules import (
                        ring_break_morph as _ring_break_morph,
                    )

                    self._lambda_schedule = _ring_break_morph()
                    self._lambda_schedule_name = "ring_break_morph"
                elif keyword == "reverse_ring_break_morph":
                    from .._utils._schedules import (
                        reverse_ring_break_morph as _reverse_ring_break_morph,
                    )

                    self._lambda_schedule = _reverse_ring_break_morph()
                    self._lambda_schedule_name = "reverse_ring_break_morph"
                elif keyword == "annihilate":
                    self._lambda_schedule = None
                    self._lambda_schedule_name = "annihilate"
                elif keyword == "decouple":
                    self._lambda_schedule = None
                    self._lambda_schedule_name = "decouple"
                else:
                    schedule = self._from_string(
                        lambda_schedule,
                        "lambda_schedule",
                        hint=", or one of the following strings: "
                        f"{', '.join(self._choices['lambda_schedule'])}",
                    )
                    if not isinstance(schedule, _LambdaSchedule):
                        raise ValueError(
                            f"'lambda_schedule' deserialised to a "
                            f"'{type(schedule).__name__}', not a 'LambdaSchedule'."
                        )
                    self._lambda_schedule = schedule
                    self._lambda_schedule_name = None
            else:
                self._lambda_schedule = lambda_schedule
                self._lambda_schedule_name = None
        else:
            self._lambda_schedule = _LambdaSchedule.standard_morph()
            self._lambda_schedule_name = "standard_morph"

    def _build_deferred_schedule(self):
        """
        Build the ABFE schedules, which depend on the soft-core settings and
        the lever of any Boresch restraint.
        """
        fix_epsilon = self.softcore_form == "beutler" and self._beutler_fix_epsilon
        restraint_lever = self._boresch_restraint_lever() or "split"
        if self._lambda_schedule_name == "annihilate":
            from .._utils._schedules import annihilate as _annihilate

            return _annihilate(fix_epsilon=fix_epsilon, restraint_lever=restraint_lever)
        elif self._lambda_schedule_name == "decouple":
            from .._utils._schedules import decouple as _decouple

            return _decouple(fix_epsilon=fix_epsilon, restraint_lever=restraint_lever)

    def _boresch_restraint_lever(self):
        """
        Return the lever of the Boresch restraints, or None if there are none.
        """
        levers = {
            restraint.restraint_lever()
            for restraint in self._restraints or []
            if isinstance(restraint, _sr.mm.BoreschRestraints)
        }
        if len(levers) > 1:
            raise ValueError(
                "All Boresch restraints must use the same 'restraint_lever', "
                f"got {', '.join(sorted(levers))}."
            )
        return levers.pop() if levers else None

    @property
    def charge_scale_factor(self):
        return self._charge_scale_factor

    @charge_scale_factor.setter
    def charge_scale_factor(self, charge_scale_factor):
        if not isinstance(charge_scale_factor, float):
            try:
                charge_scale_factor = float(charge_scale_factor)
            except Exception:
                raise ValueError("'charge_scale_factor' must be a float")
        self._charge_scale_factor = charge_scale_factor
        # Update the lambda schedule if it is charge scaled morph.
        if getattr(self, "_lambda_schedule_name", None) == "charge_scaled_morph":
            from sire.cas import LambdaSchedule as _LambdaSchedule

            self._lambda_schedule = _LambdaSchedule.charge_scaled_morph(
                self._charge_scale_factor
            )

    @property
    def torsion_window(self):
        return self._torsion_window

    @torsion_window.setter
    def torsion_window(self, torsion_window):
        if isinstance(torsion_window, bool):
            torsion_window = str(torsion_window)
        if not isinstance(torsion_window, str):
            raise TypeError("'torsion_window' must be of type 'str' or 'bool'")
        torsion_window = torsion_window.lower().replace(" ", "")
        if torsion_window not in self._choices["torsion_window"]:
            raise ValueError(
                "'torsion_window' not recognised. Valid options are: "
                f"{', '.join(self._choices['torsion_window'])}"
            )
        self._torsion_window = torsion_window

    @property
    def swap_end_states(self):
        return self._swap_end_states

    @swap_end_states.setter
    def swap_end_states(self, swap_end_states):
        if not isinstance(swap_end_states, bool):
            raise ValueError("'swap_end_states' must be of type 'bool'")
        self._swap_end_states = swap_end_states

    @property
    def shift_coulomb(self):
        return self._shift_coulomb

    @shift_coulomb.setter
    def shift_coulomb(self, shift_coulomb):
        if not isinstance(shift_coulomb, str):
            raise TypeError("'shift_coulomb' must be of type 'str'")

        from sire.units import angstrom

        try:
            sc = _sr.u(shift_coulomb)
        except:
            raise ValueError(
                f"Unable to parse 'shift_coulomb' as a Sire GeneralUnit: {shift_coulomb}"
            )
        if not sc.has_same_units(angstrom):
            raise ValueError("'shift_coulomb' units are invalid.")

        self._shift_coulomb = sc

    @property
    def shift_delta(self):
        return self._shift_delta

    @shift_delta.setter
    def shift_delta(self, shift_delta):
        if not isinstance(shift_delta, str):
            raise TypeError("'shift_delta' must be of type 'str'")

        from sire.units import angstrom

        try:
            sd = _sr.u(shift_delta)
        except:
            raise ValueError(
                f"Unable to parse 'shift_delta' as a Sire GeneralUnit: {shift_delta}"
            )
        if not sd.has_same_units(angstrom):
            raise ValueError("'shift_delta' units are invalid.")

        self._shift_delta = sd

    @property
    def restraints(self):
        return self._restraints

    @restraints.setter
    def restraints(self, restraints):
        # If not supplied as a list, convert to a list. Note that a string is
        # itself iterable, so must be wrapped explicitly.
        if restraints is not None:
            if isinstance(restraints, str) or not isinstance(restraints, _Iterable):
                restraints = [restraints]

            # Resolve each entry, keeping objects and deserialised strings in
            # the order they were given.
            resolved_restraints = []
            for restraint in restraints:
                if isinstance(restraint, str):
                    restraint = self._from_string(restraint.strip(), "restraints")

                # A stream file may hold a list of sets of restraints, e.g. the
                # pair used for a ring-breaking perturbation.
                if isinstance(restraint, _Iterable):
                    resolved_restraints.extend(restraint)
                else:
                    resolved_restraints.append(restraint)

            # Check that all restraints are of the correct type.
            for restraint in resolved_restraints:
                if not isinstance(restraint, _sr.mm._MM.Restraints):
                    raise ValueError(
                        "'restraints' must be a sire.mm._MM.Restraints object, or a list of these objects."
                    )

            restraints = resolved_restraints

        self._restraints = restraints

    @property
    def constraint(self):
        return self._constraint

    @constraint.setter
    def constraint(self, constraint):
        if constraint is not None:
            if not isinstance(constraint, str):
                raise TypeError("'constraint' must be of type 'str'")
            constraint = constraint.lower().replace(" ", "")
            if constraint not in self._choices["constraint"]:
                raise ValueError(
                    f"'constraint' not recognised. Valid constraints are: {', '.join(self._choices['constraint'])}"
                )
            else:
                self._constraint = constraint
        else:
            self._constraint = "none"

    @property
    def perturbable_constraint(self):
        return self._perturbable_constraint

    @perturbable_constraint.setter
    def perturbable_constraint(self, perturbable_constraint):
        if perturbable_constraint is not None:
            if not isinstance(perturbable_constraint, str):
                raise TypeError("'perturbable_constraint' must be of type 'str'")
            perturbable_constraint = perturbable_constraint.lower().replace(" ", "")
            if perturbable_constraint not in self._choices["perturbable_constraint"]:
                raise ValueError(
                    f"'perturbable_constraint' not recognised. Valid constraints are: {', '.join(self._choices['perturbable_constraint'])}"
                )
            else:
                self._perturbable_constraint = perturbable_constraint
        else:
            self._perturbable_constraint = None

    @property
    def include_constrained_energies(self):
        return self._include_constrained_energies

    @include_constrained_energies.setter
    def include_constrained_energies(self, include_constrained_energies):
        if not isinstance(include_constrained_energies, bool):
            raise ValueError("'include_constrained_energies' must be of type 'bool'")
        self._include_constrained_energies = include_constrained_energies

    @property
    def dynamic_constraints(self):
        return self._dynamic_constraints

    @dynamic_constraints.setter
    def dynamic_constraints(self, dynamic_constraints):
        if not isinstance(dynamic_constraints, bool):
            raise ValueError("'dynamic_constraints' must be of type 'bool'")
        self._dynamic_constraints = dynamic_constraints

    @property
    def ghost_modifications(self):
        return self._ghost_modifications

    @ghost_modifications.setter
    def ghost_modifications(self, ghost_modifications):
        if not isinstance(ghost_modifications, bool):
            raise ValueError("'ghost_modifications' must be of type 'bool'")
        self._ghost_modifications = ghost_modifications

    @property
    def ghostly_kwargs(self):
        return self._ghostly_kwargs

    @ghostly_kwargs.setter
    def ghostly_kwargs(self, ghostly_kwargs):
        import inspect
        import yaml

        from ghostly import modify

        if ghostly_kwargs is None:
            ghostly_kwargs = {}

        # Convert key=value strings from the command line, parsing each value
        # as YAML so that numbers and booleans have the correct type.
        elif isinstance(ghostly_kwargs, (list, tuple)):
            kwargs = {}
            for item in ghostly_kwargs:
                if not isinstance(item, str) or "=" not in item:
                    raise ValueError(
                        f"'ghostly_kwargs' entries must be 'key=value' strings, got: {item}"
                    )
                key, value = item.split("=", 1)
                kwargs[key.strip()] = yaml.safe_load(value)
            ghostly_kwargs = kwargs

        if not isinstance(ghostly_kwargs, dict):
            raise TypeError(
                "'ghostly_kwargs' must be of type 'dict' or a list of 'key=value' strings"
            )

        params = inspect.signature(modify).parameters
        for key, value in ghostly_kwargs.items():
            if key not in params or key == "system":
                valid = ", ".join(p for p in params if p != "system")
                raise ValueError(
                    f"'ghostly_kwargs' option not recognised: {key}. Valid options are: {valid}"
                )
            default = params[key].default
            if isinstance(default, bool):
                if not isinstance(value, bool):
                    raise ValueError(f"'ghostly_kwargs' option '{key}' must be a bool")
            elif isinstance(default, (int, float)):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(
                        f"'ghostly_kwargs' option '{key}' must be a number"
                    )

        self._ghostly_kwargs = ghostly_kwargs

    @property
    def fix_perturbable_zero_sigmas(self):
        return self._fix_perturbable_zero_sigmas

    @fix_perturbable_zero_sigmas.setter
    def fix_perturbable_zero_sigmas(self, fix_perturbable_zero_sigmas):
        if not isinstance(fix_perturbable_zero_sigmas, bool):
            raise ValueError("'fix_perturbable_zero_sigmas' must be of type 'bool'")
        self._fix_perturbable_zero_sigmas = fix_perturbable_zero_sigmas

    @property
    def charge_difference(self):
        return self._charge_difference

    @charge_difference.setter
    def charge_difference(self, charge_difference):
        if charge_difference is not None:
            if not isinstance(charge_difference, int):
                try:
                    charge_difference = int(charge_difference)
                except:
                    raise ValueError("'charge_difference' must be an integer")
        self._charge_difference = charge_difference

    @property
    def coalchemical_restraint_dist(self):
        return self._coalchemical_restraint_dist

    @coalchemical_restraint_dist.setter
    def coalchemical_restraint_dist(self, coalchemical_restraint_dist):
        if coalchemical_restraint_dist is not None:
            if not isinstance(coalchemical_restraint_dist, str):
                raise TypeError("'coalchemical_restraint_dist' must be of type 'str'")

            from sire.units import angstrom

            try:
                c = _sr.u(coalchemical_restraint_dist)
            except:
                raise ValueError(
                    "Unable to parse 'coalchemical_restraint_dist' as a "
                    f"Sire GeneralUnit: {coalchemical_restraint_dist}"
                )
            if not c.has_same_units(angstrom):
                raise ValueError("'coalchemical_restraint_dist' units are invalid.")

            self._coalchemical_restraint_dist = c
        else:
            self._coalchemical_restraint_dist = None

    @property
    def com_reset_frequency(self):
        return self._com_reset_frequency

    @com_reset_frequency.setter
    def com_reset_frequency(self, com_reset_frequency):
        if not isinstance(com_reset_frequency, int):
            try:
                com_reset_frequency = int(com_reset_frequency)
            except Exception:
                raise ValueError("'com_reset_frequency' must of type 'int'")
        self._com_reset_frequency = com_reset_frequency

    @property
    def minimise(self):
        return self._minimise

    @minimise.setter
    def minimise(self, minimise):
        if not isinstance(minimise, bool):
            raise ValueError("'minimise' must be of type 'bool'")
        if not minimise:
            _logger.warning(
                "Minimisation is highly recommended for increased stability."
            )
        self._minimise = minimise

    @property
    def minimisation_constraints(self):
        return self._minimisation_constraints

    @minimisation_constraints.setter
    def minimisation_constraints(self, minimisation_constraints):
        if not isinstance(minimisation_constraints, bool):
            raise ValueError("'minimisation_constraints' must be of type 'bool'")
        self._minimisation_constraints = minimisation_constraints

    @property
    def minimisation_errors(self):
        return self._minimisation_errors

    @minimisation_errors.setter
    def minimisation_errors(self, minimisation_errors):
        if not isinstance(minimisation_errors, bool):
            raise ValueError("'minimisation_errors' must be of type 'bool'")
        self._minimisation_errors = minimisation_errors

    @property
    def equilibration_time(self):
        return self._equilibration_time

    @equilibration_time.setter
    def equilibration_time(self, equilibration_time):
        if isinstance(equilibration_time, str):
            equilibration_time = [equilibration_time]
        elif not isinstance(equilibration_time, (list, tuple)) or not all(
            isinstance(x, str) for x in equilibration_time
        ):
            raise TypeError(
                "'equilibration_time' must be of type 'str', or a list of 'str'"
            )

        if len(equilibration_time) == 0:
            raise ValueError("'equilibration_time' must not be empty.")

        from sire.units import picosecond

        times = []
        for time in equilibration_time:
            try:
                t = _sr.u(time)
            except:
                raise ValueError(
                    f"Unable to parse 'equilibration_time' as a Sire GeneralUnit: {time}"
                )

            if t.value() != 0 and not t.has_same_units(picosecond):
                raise ValueError("'equilibration_time' units are invalid.")

            times.append(t)

        if len(times) == 1:
            times = times[0]
        self._equilibration_time = times

    @property
    def equilibration_timestep(self):
        return self._equilibration_timestep

    @equilibration_timestep.setter
    def equilibration_timestep(self, equilibration_timestep):
        if not isinstance(equilibration_timestep, str):
            raise TypeError("'equilibration_timestep' must be of type 'str'")

        from sire.units import femtosecond

        try:
            t = _sr.u(equilibration_timestep)
        except:
            raise valueError(
                f"Unable to parse 'equilibration_timestep' as a Sire GeneralUnit: {equilibration_timestep}"
            )

        if t.value() != 0 and not t.has_same_units(femtosecond):
            raise ValueError("'equilibration_timestep' units are invalid.")

        if t.value() == 0:
            _logger.warning(
                "Equilibration timestep is zero - simulation will not run. Set 'equilibration_timestep' to a non-zero value."
            )

        self._equilibration_timestep = t

    @property
    def equilibration_constraints(self):
        return self._equilibration_constraints

    @equilibration_constraints.setter
    def equilibration_constraints(self, equilibration_constraints):
        if not isinstance(equilibration_constraints, bool):
            raise ValueError("'equilibration_constraints' must be of type 'bool'")
        self._equilibration_constraints = equilibration_constraints

        if not equilibration_constraints and self.equilibration_timestep > _sr.u("1fs"):
            _logger.warning(
                "Equilibration constraints are recommeded for stability when "
                "using a timestep greater than 1fs."
            )

    @property
    def chain_equilibration(self):
        return self._chain_equilibration

    @chain_equilibration.setter
    def chain_equilibration(self, chain_equilibration):
        if not isinstance(chain_equilibration, bool):
            raise ValueError("'chain_equilibration' must be of type 'bool'")
        self._chain_equilibration = chain_equilibration

    @property
    def chain_equilibration_scale(self):
        return self._chain_equilibration_scale

    @chain_equilibration_scale.setter
    def chain_equilibration_scale(self, chain_equilibration_scale):
        if isinstance(chain_equilibration_scale, bool):
            raise ValueError("'chain_equilibration_scale' must be a float")
        try:
            chain_equilibration_scale = float(chain_equilibration_scale)
        except Exception:
            raise ValueError("'chain_equilibration_scale' must be a float")
        if not 0.0 < chain_equilibration_scale <= 1.0:
            raise ValueError("'chain_equilibration_scale' must be in (0, 1]")
        self._chain_equilibration_scale = chain_equilibration_scale

    @property
    def energy_frequency(self):
        return self._energy_frequency

    @energy_frequency.setter
    def energy_frequency(self, energy_frequency):
        if not isinstance(energy_frequency, str):
            raise TypeError("'energy_frequency' must be of type 'str'")

        from sire.units import picosecond

        try:
            t = _sr.u(energy_frequency)
        except:
            raise ValueError(
                f"Unable to parse 'energy_frequency' as a Sire GeneralUnit: {energy_frequency}"
            )

        if t.value() != 0 and not t.has_same_units(picosecond):
            raise ValueError("'energy_frequency' units are invalid.")

        self._energy_frequency = t

    @property
    def save_trajectories(self):
        return self._save_trajectories

    @save_trajectories.setter
    def save_trajectories(self, save_trajectories):
        if not isinstance(save_trajectories, bool):
            raise ValueError("'save_trajectories' must be of type 'bool'")
        self._save_trajectories = save_trajectories

    @property
    def frame_frequency(self):
        return self._frame_frequency

    @frame_frequency.setter
    def frame_frequency(self, frame_frequency):
        if not isinstance(frame_frequency, str):
            raise TypeError("'frame_frequency' must be of type 'str'")

        from sire.units import picosecond

        try:
            t = _sr.u(frame_frequency)
        except:
            raise ValueError(
                f"Unable to parse 'frame_frequency' as a Sire GeneralUnit: {frame_frequency}"
            )

        if t.value() != 0 and not t.has_same_units(picosecond):
            raise ValueError("'frame_frequency' units are invalid.")

        self._frame_frequency = t

    @property
    def save_velocities(self):
        return self._save_velocities

    @save_velocities.setter
    def save_velocities(self, save_velocities):
        if not isinstance(save_velocities, bool):
            raise ValueError("'save_velocities' must be of type 'bool'")
        self._save_velocities = save_velocities

    @property
    def checkpoint_frequency(self):
        return self._checkpoint_frequency

    @checkpoint_frequency.setter
    def checkpoint_frequency(self, checkpoint_frequency):
        if not isinstance(checkpoint_frequency, str):
            raise TypeError("'checkpoint_frequency' must be of type 'str'")

        from sire.units import picosecond

        try:
            t = _sr.u(checkpoint_frequency)
        except:
            raise ValueError(
                f"Unable to parse 'checkpoint_frequency' as a Sire GeneralUnit: {checkpoint_frequency}"
            )

        if t.value() != 0 and not t.has_same_units(picosecond):
            raise ValueError("'checkpoint_frequency' units are invalid.")

        if (
            t.value() < self._energy_frequency.value()
            and t.value() < self._frame_frequency.value()
            and t.value() > 0
        ):
            _logger.warning(
                "Checkpoint frequency is low. Should be greater min(energy_frequency, frame_frequency)"
            )
        if t.value() > self._runtime.value():
            _logger.warning(
                "Checkpoint frequency < runtime, checkpointing will not occur before runtime is reached."
            )
            t = _sr.u("0ps")
        self._checkpoint_frequency = t

    @property
    def num_checkpoint_workers(self):
        return self._num_checkpoint_workers

    @num_checkpoint_workers.setter
    def num_checkpoint_workers(self, num_checkpoint_workers):
        if num_checkpoint_workers is not None:
            if not isinstance(num_checkpoint_workers, int):
                try:
                    num_checkpoint_workers = int(num_checkpoint_workers)
                except:
                    raise ValueError("'num_checkpoint_workers' must be of type 'int'")
            if num_checkpoint_workers < 1:
                raise ValueError("'num_checkpoint_workers' must be greater than 0")
        self._num_checkpoint_workers = num_checkpoint_workers

    @property
    def platform(self):
        return self._platform

    @platform.setter
    def platform(self, platform):
        import os as _os

        if not isinstance(platform, str):
            raise TypeError("'platform' must be of type 'str'")
        platform = platform.lower().replace(" ", "")
        if platform not in self._choices["platform"]:
            raise ValueError(
                f"Platform not recognised. Valid platforms are: {', '.join(self._choices['platform'])}"
            )
        if platform == "cuda" and _os.environ.get("CUDA_VISIBLE_DEVICES") is None:
            raise ValueError("CUDA platform requested but CUDA_VISIBLE_DEVICES not set")
        elif platform == "opencl" and _os.environ.get("OPENCL_VISIBLE_DEVICES") is None:
            raise ValueError(
                "OpenCL platform requested but OPENCL_VISIBLE_DEVICES not set"
            )
        elif platform == "hip" and _os.environ.get("HIP_VISIBLE_DEVICES") is None:
            raise ValueError("HIP platform requested but HIP_VISIBLE_DEVICES not set")
        else:
            # Set platform in order of priority.

            # CUDA.
            if "cuda" in self._choices["platform"] and platform in ["cuda", "auto"]:
                self._platform = "cuda"

            # OpenCL.
            elif "opencl" in self._choices["platform"] and platform in [
                "opencl",
                "auto",
            ]:
                self._platform = "opencl"

            # HIP.
            elif "hip" in self._choices["platform"] and platform in ["hip", "auto"]:
                self._platform = "hip"

            # Metal.
            elif "metal" in self._choices["platform"] and platform in ["auto", "metal"]:
                self._platform = "metal"

            # Reference.
            elif "reference" in self._choices["platform"] and platform in [
                "auto",
                "reference",
            ]:
                self._platform = "reference"

            # CPU. (Fallback.)
            else:
                self._platform = "cpu"

    @property
    def precision(self):
        return self._precision

    @precision.setter
    def precision(self, precision):
        if not isinstance(precision, str):
            raise TypeError("'precision' must be of type 'str'")
        precision = precision.lower().replace(" ", "")
        if precision not in self._choices["precision"]:
            raise ValueError(
                f"'precision' not recognised. Valid options are: {', '.join(self._choices['precision'])}"
            )
        self._precision = precision

    @property
    def max_threads(self):
        return self._max_threads

    @max_threads.setter
    def max_threads(self, max_threads):
        import os as _os

        if max_threads is None or (
            isinstance(max_threads, str)
            and max_threads.lower().replace(" ", "") == "none"
        ):
            self._max_threads = _os.cpu_count()

        else:
            try:
                self._max_threads = int(max_threads)
            except:
                raise ValueError("'max_threads' must be of type 'int'")
            if self._platform == "CUDA":
                _logger.warning(
                    "CUDA platform requested but max_threads set - ignoring max_threads"
                )

    @property
    def max_gpus(self):
        return self._max_gpus

    @max_gpus.setter
    def max_gpus(self, max_gpus):
        import os as _os

        if max_gpus is None or (
            isinstance(max_gpus, str) and max_gpus.lower().replace(" ", "") == "none"
        ):
            if "CUDA_VISIBLE_DEVICES" in _os.environ:
                self._max_gpus = len(_os.environ["CUDA_VISIBLE_DEVICES"].split(","))
            elif "OPENCL_VISIBLE_DEVICES" in _os.environ:
                self._max_gpus = len(_os.environ["OPENCL_VISIBLE_DEVICES"].split(","))
            elif "HIP_VISIBLE_DEVICES" in _os.environ:
                self._max_gpus = len(_os.environ["HIP_VISIBLE_DEVICES"].split(","))
            else:
                self._max_gpus = 0
        else:
            try:
                self._max_gpus = int(max_gpus)
            except:
                raise ValueError("'max_gpus' must be of type 'int'")
            if self._platform == "CPU":
                _logger.warning(
                    "CPU platform requested but max_gpus set - ignoring max_gpus"
                )

    @property
    def max_sire_threads(self):
        return self._max_sire_threads

    @max_sire_threads.setter
    def max_sire_threads(self, max_sire_threads):
        if max_sire_threads is not None:
            try:
                self._max_sire_threads = int(max_sire_threads)
            except:
                raise ValueError("'max_sire_threads' must be of type 'int'")
        else:
            self._max_sire_threads = None

    @property
    def opencl_platform_index(self):
        return self._opencl_platform_index

    @opencl_platform_index.setter
    def opencl_platform_index(self, opencl_platform_index):
        if not isinstance(opencl_platform_index, int):
            try:
                opencl_platform_index = int(opencl_platform_index)
            except:
                raise ValueError("'opencl_platform_index' must be of type 'int'")
        if opencl_platform_index < 0:
            raise ValueError(
                "'opencl_platform_index' must be greater than or equal to 0"
            )
        self._opencl_platform_index = opencl_platform_index

    @property
    def oversubscription_factor(self):
        return self._oversubscription_factor

    @oversubscription_factor.setter
    def oversubscription_factor(self, oversubscription_factor):
        if not isinstance(oversubscription_factor, int):
            try:
                oversubscription_factor = int(oversubscription_factor)
            except:
                raise ValueError("'oversubscription_factor' must be of type 'int'")

        if oversubscription_factor < 1:
            raise ValueError("'oversubscription_factor' must be greater than 1")

        self._oversubscription_factor = oversubscription_factor

    @property
    def replica_exchange(self):
        return self._replica_exchange

    @replica_exchange.setter
    def replica_exchange(self, replica_exchange):
        if not isinstance(replica_exchange, bool):
            raise ValueError("'replica_exchange' must be of type 'bool'")
        self._replica_exchange = replica_exchange

    @property
    def max_contexts(self):
        return self._max_contexts

    @max_contexts.setter
    def max_contexts(self, max_contexts):
        if max_contexts is None or (
            isinstance(max_contexts, str)
            and max_contexts.lower().replace(" ", "") == "none"
        ):
            self._max_contexts = None
            return

        if not isinstance(max_contexts, int):
            try:
                max_contexts = int(max_contexts)
            except Exception:
                raise ValueError("'max_contexts' must be of type 'int'")
        if max_contexts < 1:
            raise ValueError("'max_contexts' must be greater than 0")
        self._max_contexts = max_contexts

    @property
    def update_constraints(self):
        return self._update_constraints

    @update_constraints.setter
    def update_constraints(self, update_constraints):
        if not isinstance(update_constraints, bool):
            raise ValueError("'update_constraints' must be of type 'bool'")
        self._update_constraints = update_constraints

    @property
    def constraint_lambda_index(self):
        return self._constraint_lambda_index

    @constraint_lambda_index.setter
    def constraint_lambda_index(self, constraint_lambda_index):
        if not isinstance(constraint_lambda_index, int):
            try:
                constraint_lambda_index = int(constraint_lambda_index)
            except Exception:
                raise ValueError("'constraint_lambda_index' must be of type 'int'")
        if constraint_lambda_index < 0:
            raise ValueError(
                "'constraint_lambda_index' must be greater than or equal to 0"
            )
        self._constraint_lambda_index = constraint_lambda_index

    @property
    def adaptive_repex(self):
        return self._adaptive_repex

    @adaptive_repex.setter
    def adaptive_repex(self, adaptive_repex):
        if not isinstance(adaptive_repex, bool):
            raise ValueError("'adaptive_repex' must be of type 'bool'")
        self._adaptive_repex = adaptive_repex

    @property
    def adaptive_mix_interval(self):
        return self._adaptive_mix_interval

    @adaptive_mix_interval.setter
    def adaptive_mix_interval(self, adaptive_mix_interval):
        if not isinstance(adaptive_mix_interval, int):
            try:
                adaptive_mix_interval = int(adaptive_mix_interval)
            except Exception:
                raise ValueError("'adaptive_mix_interval' must be of type 'int'")
        if adaptive_mix_interval < 1:
            raise ValueError("'adaptive_mix_interval' must be greater than 0")
        self._adaptive_mix_interval = adaptive_mix_interval

    @property
    def adaptive_burn_in(self):
        return self._adaptive_burn_in

    @adaptive_burn_in.setter
    def adaptive_burn_in(self, adaptive_burn_in):
        if not isinstance(adaptive_burn_in, str):
            raise TypeError("'adaptive_burn_in' must be of type 'str'")

        from sire.units import picosecond

        try:
            t = _sr.u(adaptive_burn_in)
        except:
            raise ValueError(
                f"Unable to parse 'adaptive_burn_in' as a Sire GeneralUnit: {adaptive_burn_in}"
            )

        if t.value() != 0 and not t.has_same_units(picosecond):
            raise ValueError("'adaptive_burn_in' units are invalid.")

        self._adaptive_burn_in = t

    @property
    def adaptive_min_samples(self):
        return self._adaptive_min_samples

    @adaptive_min_samples.setter
    def adaptive_min_samples(self, adaptive_min_samples):
        if not isinstance(adaptive_min_samples, int):
            try:
                adaptive_min_samples = int(adaptive_min_samples)
            except Exception:
                raise ValueError("'adaptive_min_samples' must be of type 'int'")
        if adaptive_min_samples < 1:
            raise ValueError("'adaptive_min_samples' must be greater than 0")
        self._adaptive_min_samples = adaptive_min_samples

    @property
    def adaptive_rank_frequency(self):
        return self._adaptive_rank_frequency

    @adaptive_rank_frequency.setter
    def adaptive_rank_frequency(self, adaptive_rank_frequency):
        if adaptive_rank_frequency is not None:
            if not isinstance(adaptive_rank_frequency, str):
                raise TypeError("'adaptive_rank_frequency' must be of type 'str'")

            from sire.units import picosecond

            try:
                t = _sr.u(adaptive_rank_frequency)
            except:
                raise ValueError(
                    "Unable to parse 'adaptive_rank_frequency' as a Sire "
                    f"GeneralUnit: {adaptive_rank_frequency}"
                )

            if t.value() <= 0 or not t.has_same_units(picosecond):
                raise ValueError("'adaptive_rank_frequency' must be a positive time.")

            self._adaptive_rank_frequency = t
        else:
            self._adaptive_rank_frequency = None

    @property
    def randomise_velocities(self):
        return self._randomise_velocities

    @randomise_velocities.setter
    def randomise_velocities(self, randomise_velocities):
        if not isinstance(randomise_velocities, bool):
            raise ValueError("'randomise_velocities' must be of type 'bool'")
        self._randomise_velocities = randomise_velocities

    @property
    def perturbed_system(self):
        return self._perturbed_system

    @perturbed_system.setter
    def perturbed_system(self, perturbed_system):
        if perturbed_system is not None:
            if isinstance(perturbed_system, _sr.system.System):
                self._perturbed_system = perturbed_system
                self._perturbed_system_file = None
            elif isinstance(perturbed_system, str):
                import os

                if not os.path.exists(perturbed_system):
                    raise ValueError(
                        f"'perturbed_system' stream file does not exist: {perturbed_system}"
                    )

                try:
                    self._perturbed_system = _sr.stream.load(perturbed_system)
                    self._perturbed_system_file = perturbed_system
                except Exception as e:
                    raise ValueError(
                        f"Unable to load 'perturbed_system' stream file: {e}"
                    )
            else:
                raise TypeError(
                    "'perturbed_system' must be of type 'sr.system.System' or 'str'"
                )
        else:
            self._perturbed_system = None
            self._perturbed_system_file = None

    @property
    def terminal_flip_frequency(self):
        return self._terminal_flip_frequency

    @terminal_flip_frequency.setter
    def terminal_flip_frequency(self, terminal_flip_frequency):
        if terminal_flip_frequency is not None:
            if not isinstance(terminal_flip_frequency, str):
                raise TypeError("'terminal_flip_frequency' must be of type 'str'")

            from sire.units import picosecond

            try:
                t = _sr.u(terminal_flip_frequency)
            except Exception:
                raise ValueError(
                    f"Unable to parse 'terminal_flip_frequency' as a Sire GeneralUnit: "
                    f"{terminal_flip_frequency}"
                )

            if t.value() != 0 and not t.has_same_units(picosecond):
                raise ValueError("'terminal_flip_frequency' units are invalid.")

            self._terminal_flip_frequency = t
        else:
            self._terminal_flip_frequency = None

    @property
    def terminal_flip_angle(self):
        return self._terminal_flip_angle

    @terminal_flip_angle.setter
    def terminal_flip_angle(self, terminal_flip_angle):
        if terminal_flip_angle is not None:
            if not isinstance(terminal_flip_angle, str):
                raise TypeError("'terminal_flip_angle' must be of type 'str'")

            from sire.units import degrees

            try:
                a = _sr.u(terminal_flip_angle)
            except Exception:
                raise ValueError(
                    f"Unable to parse 'terminal_flip_angle' as a Sire GeneralUnit: "
                    f"{terminal_flip_angle}"
                )

            if not a.has_same_units(degrees):
                raise ValueError("'terminal_flip_angle' units are invalid.")

            self._terminal_flip_angle = a
        else:
            self._terminal_flip_angle = None

    @property
    def terminal_flip_max_mobile_atoms(self):
        return self._terminal_flip_max_mobile_atoms

    @terminal_flip_max_mobile_atoms.setter
    def terminal_flip_max_mobile_atoms(self, terminal_flip_max_mobile_atoms):
        if terminal_flip_max_mobile_atoms is not None:
            if not isinstance(terminal_flip_max_mobile_atoms, int):
                try:
                    terminal_flip_max_mobile_atoms = int(terminal_flip_max_mobile_atoms)
                except:
                    raise ValueError(
                        "'terminal_flip_max_mobile_atoms' must be of type 'int'"
                    )
            if terminal_flip_max_mobile_atoms < 1:
                raise ValueError(
                    "'terminal_flip_max_mobile_atoms' must be greater than 0"
                )
        self._terminal_flip_max_mobile_atoms = terminal_flip_max_mobile_atoms

    @property
    def gcmc(self):
        return self._gcmc

    @gcmc.setter
    def gcmc(self, gcmc):
        if not isinstance(gcmc, bool):
            raise ValueError("'gcmc' must be of type 'bool'")

        # GCMC isn't supported on macOS.
        if gcmc:
            import platform as _platform

            if _platform.system() == "Darwin":
                raise ValueError("GCMC is not supported on macOS systems.")

        self._gcmc = gcmc

    @property
    def gcmc_frequency(self):
        return self._gcmc_frequency

    @gcmc_frequency.setter
    def gcmc_frequency(self, gcmc_frequency):
        if gcmc_frequency is not None:
            if not isinstance(gcmc_frequency, str):
                raise TypeError("'gcmc_frequency' must be of type 'str'")

            from sire.units import picosecond

            try:
                t = _sr.u(gcmc_frequency)
            except:
                raise ValueError(
                    f"Unable to parse 'gcmc_frequency' as a Sire GeneralUnit: {gcmc_frequency}"
                )

            if t.value() != 0 and not t.has_same_units(picosecond):
                raise ValueError("'gcmc_frequency' units are invalid.")

            self._gcmc_frequency = t
        else:
            self._gcmc_frequency = None

    @property
    def gcmc_selection(self):
        return self._gcmc_selection

    @gcmc_selection.setter
    def gcmc_selection(self, gcmc_selection):
        if gcmc_selection is not None:
            if not isinstance(gcmc_selection, str):
                raise TypeError("'gcmc_selection' must be of type 'str'")
            # Allow the entire simulation volume to be chosen from the command line.
            if gcmc_selection.strip().lower() == "none":
                gcmc_selection = None
            elif gcmc_selection.strip().lower() == "auto":
                gcmc_selection = "auto"
        self._gcmc_selection = gcmc_selection

    @property
    def gcmc_excess_chemical_potential(self):
        return self._gcmc_excess_chemical_potential

    @gcmc_excess_chemical_potential.setter
    def gcmc_excess_chemical_potential(self, gcmc_excess_chemical_potential):
        if not isinstance(gcmc_excess_chemical_potential, str):
            raise TypeError("'gcmc_excess_chemical_potential' must be of type 'str'")

        from sire.units import kcal_per_mol

        try:
            gcmc_e = _sr.u(gcmc_excess_chemical_potential)
        except:
            raise ValueError(
                "Unable to parse 'gcmc_excess_chemical_potential' "
                f"as a Sire GeneralUnit: {gcmc_excess_chemical_potential}"
            )

        if not gcmc_e.has_same_units(kcal_per_mol):
            raise ValueError("'gcmc_excess_chemical_potential' units are invalid.")

        self._gcmc_excess_chemical_potential = gcmc_e

    @property
    def gcmc_standard_volume(self):
        return self._gcmc_standard_volume

    @gcmc_standard_volume.setter
    def gcmc_standard_volume(self, gcmc_standard_volume):
        if not isinstance(gcmc_standard_volume, str):
            raise TypeError("'gcmc_standard_volume' must be of type 'str'")

        from sire.units import angstrom3

        try:
            gcmc_v = _sr.u(gcmc_standard_volume)
        except:
            raise ValueError(
                "Unable to parse 'gcmc_standard_volume' "
                f"as a Sire GeneralUnit: {gcmc_standard_volume}"
            )

        if not gcmc_v.has_same_units(angstrom3):
            raise ValueError("'gcmc_standard_volume' units are invalid.")

        self._gcmc_standard_volume = gcmc_v

    @property
    def gcmc_num_waters(self):
        return self._gcmc_num_waters

    @gcmc_num_waters.setter
    def gcmc_num_waters(self, gcmc_num_waters):
        if (
            isinstance(gcmc_num_waters, str)
            and gcmc_num_waters.strip().lower() == "auto"
        ):
            self._gcmc_num_waters = "auto"
            return
        if gcmc_num_waters is not None:
            if not isinstance(gcmc_num_waters, int):
                try:
                    gcmc_num_waters = int(gcmc_num_waters)
                except:
                    raise ValueError("'gcmc_num_waters' must be an integer")

            if gcmc_num_waters < 0:
                raise ValueError("'gcmc_num_waters' must be greater than or equal to 0")
        self._gcmc_num_waters = gcmc_num_waters

    @property
    def gcmc_radius(self):
        return self._gcmc_radius

    @gcmc_radius.setter
    def gcmc_radius(self, gcmc_radius):
        if not isinstance(gcmc_radius, str):
            raise TypeError("'gcmc_radius' must be of type 'str'")

        if gcmc_radius.strip().lower() == "auto":
            self._gcmc_radius = "auto"
            return

        from sire.units import angstrom

        try:
            gcmc_r = _sr.u(gcmc_radius)
        except:
            raise ValueError(
                f"Unable to parse 'gcmc_radius' as a Sire GeneralUnit: {gcmc_radius}"
            )

        if not gcmc_r.has_same_units(angstrom):
            raise ValueError("'gcmc_radius' units are invalid.")

        self._gcmc_radius = gcmc_r

    @property
    def gcmc_radius_padding(self):
        return self._gcmc_radius_padding

    @gcmc_radius_padding.setter
    def gcmc_radius_padding(self, gcmc_radius_padding):
        if not isinstance(gcmc_radius_padding, str):
            raise TypeError("'gcmc_radius_padding' must be of type 'str'")

        from sire.units import angstrom

        try:
            padding = _sr.u(gcmc_radius_padding)
        except Exception:
            raise ValueError(
                "Unable to parse 'gcmc_radius_padding' as a Sire GeneralUnit: "
                f"{gcmc_radius_padding}"
            )

        if not padding.has_same_units(angstrom):
            raise ValueError("'gcmc_radius_padding' units are invalid.")

        if padding.value() <= 0:
            raise ValueError("'gcmc_radius_padding' must be greater than 0")

        self._gcmc_radius_padding = padding

    @property
    def gcmc_bulk_sampling_probability(self):
        return self._gcmc_bulk_sampling_probability

    @gcmc_bulk_sampling_probability.setter
    def gcmc_bulk_sampling_probability(self, gcmc_bulk_sampling_probability):
        if not isinstance(gcmc_bulk_sampling_probability, float):
            try:
                gcmc_bulk_sampling_probability = float(gcmc_bulk_sampling_probability)
            except Exception:
                raise ValueError("'gcmc_bulk_sampling_probability' must be a float")
        if gcmc_bulk_sampling_probability < 0.0 or gcmc_bulk_sampling_probability > 1.0:
            raise ValueError(
                "'gcmc_bulk_sampling_probability' must be between 0.0 and 1.0"
            )
        self._gcmc_bulk_sampling_probability = gcmc_bulk_sampling_probability

    @property
    def gcmc_tolerance(self):
        return self._gcmc_tolerance

    @gcmc_tolerance.setter
    def gcmc_tolerance(self, gcmc_tolerance):
        if not isinstance(gcmc_tolerance, float):
            try:
                gcmc_tolerance = float(gcmc_tolerance)
            except Exception:
                raise ValueError("'gcmc_tolerance' must be a float")
        if gcmc_tolerance < 0.0:
            raise ValueError("'gcmc_tolerance' must be greater than or equal to 0.0")
        self._gcmc_tolerance = gcmc_tolerance

    @property
    def gcmc_batch_size(self):
        return self._gcmc_batch_size

    @gcmc_batch_size.setter
    def gcmc_batch_size(self, gcmc_batch_size):
        if not isinstance(gcmc_batch_size, int):
            try:
                gcmc_batch_size = int(gcmc_batch_size)
            except Exception:
                raise ValueError("'gcmc_batch_size' must be an integer")
        if gcmc_batch_size <= 0:
            raise ValueError("'gcmc_batch_size' must be greater than 0")
        # Only set after the batch size on construction.
        if (
            hasattr(self, "_gcmc_num_attempts")
            and gcmc_batch_size > self._gcmc_num_attempts
        ):
            raise ValueError(
                "'gcmc_num_attempts' must be greater than or equal to 'gcmc_batch_size'"
            )
        self._gcmc_batch_size = gcmc_batch_size

    @property
    def gcmc_num_attempts(self):
        return self._gcmc_num_attempts

    @gcmc_num_attempts.setter
    def gcmc_num_attempts(self, gcmc_num_attempts):
        if not isinstance(gcmc_num_attempts, int):
            try:
                gcmc_num_attempts = int(gcmc_num_attempts)
            except Exception:
                raise ValueError("'gcmc_num_attempts' must be an integer")
        if gcmc_num_attempts < self._gcmc_batch_size:
            raise ValueError(
                "'gcmc_num_attempts' must be greater than or equal to 'gcmc_batch_size'"
            )
        self._gcmc_num_attempts = gcmc_num_attempts

    @property
    def use_dispersion_correction(self):
        return self._use_dispersion_correction

    @use_dispersion_correction.setter
    def use_dispersion_correction(self, use_dispersion_correction):
        if not isinstance(use_dispersion_correction, bool):
            raise TypeError("'use_dispersion_correction' must be of type 'bool'")
        self._use_dispersion_correction = use_dispersion_correction

    @property
    def rest2_scale(self):
        return self._rest2_scale

    @rest2_scale.setter
    def rest2_scale(self, rest2_scale):
        # Convert to an iterable.
        if not isinstance(rest2_scale, _Iterable):
            rest2_scale = [rest2_scale]

        # Convert to floats.
        try:
            rest2_scale = [float(x) for x in rest2_scale]
        except:
            raise ValueError("'rest2_scale' must be a float, or iterable of floats")

        # Check that all values are greater than 1.0.
        for scale in rest2_scale:
            if scale < 1.0:
                raise ValueError("'rest2_scale' must be greater than or equal to 1.0")

        if len(rest2_scale) == 1:
            rest2_scale = rest2_scale[0]
        self._rest2_scale = rest2_scale

    @property
    def rest2_selection(self):
        return self._rest2_selection

    @rest2_selection.setter
    def rest2_selection(self, rest2_selection):
        if rest2_selection is not None:
            if not isinstance(rest2_selection, str):
                raise TypeError("'rest2_selection' must be of type 'str'")
            # Allow all atoms of the perturbable molecules to be chosen from the command line.
            if rest2_selection.strip().lower() == "none":
                rest2_selection = None
            elif rest2_selection.strip().lower() == "auto":
                rest2_selection = "auto"
        self._rest2_selection = rest2_selection

    @property
    def rest2_profile(self):
        return self._rest2_profile

    @rest2_profile.setter
    def rest2_profile(self, rest2_profile):
        if not isinstance(rest2_profile, str):
            raise TypeError("'rest2_profile' must be of type 'str'")
        rest2_profile = rest2_profile.lower().replace(" ", "")
        if rest2_profile not in self._choices["rest2_profile"]:
            raise ValueError(
                "'rest2_profile' not recognised. Valid options are: "
                f"{', '.join(self._choices['rest2_profile'])}"
            )
        self._rest2_profile = rest2_profile

    @property
    def rest2_bonds(self):
        return self._rest2_bonds

    @rest2_bonds.setter
    def rest2_bonds(self, rest2_bonds):
        if isinstance(rest2_bonds, bool) or (
            isinstance(rest2_bonds, float) and not rest2_bonds.is_integer()
        ):
            raise ValueError("'rest2_bonds' must be an integer")
        if not isinstance(rest2_bonds, int):
            try:
                rest2_bonds = int(rest2_bonds)
            except Exception:
                raise ValueError("'rest2_bonds' must be an integer")
        if rest2_bonds < 0:
            raise ValueError("'rest2_bonds' must be greater than or equal to 0")
        self._rest2_bonds = rest2_bonds

    @property
    def restart(self):
        return self._restart

    @restart.setter
    def restart(self, restart):
        if not isinstance(restart, bool):
            raise ValueError("'restart' must be of type 'bool'")
        self._restart = restart

    @property
    def softcore_form(self):
        # Resolved on read, so that "auto" follows later changes to the schedule.
        if self._softcore_form == "auto":
            if getattr(self, "_lambda_schedule_name", None) in (
                "annihilate",
                "decouple",
            ):
                return "beutler"
            return "zacharias"
        return self._softcore_form

    @softcore_form.setter
    def softcore_form(self, softcore_form):
        if not isinstance(softcore_form, str):
            raise TypeError("'softcore_form' must be of type 'str'")
        softcore_form = softcore_form.lower().replace(" ", "")
        if softcore_form not in self._choices["softcore_form"]:
            raise ValueError(
                f"'softcore_form' not recognised. Valid forms are: {', '.join(self._choices['softcore_form'])}"
            )
        else:
            self._softcore_form = softcore_form

    @property
    def taylor_power(self):
        return self._taylor_power

    @taylor_power.setter
    def taylor_power(self, taylor_power):
        if not isinstance(taylor_power, int):
            try:
                taylor_power = int(taylor_power)
            except Exception:
                raise ValueError("'taylor_power' must be of type 'int'")
        if not 0 <= taylor_power <= 4:
            raise ValueError("'taylor_power' must be between 0 and 4")
        self._taylor_power = taylor_power

    @property
    def beutler_alpha(self):
        return self._beutler_alpha

    @beutler_alpha.setter
    def beutler_alpha(self, beutler_alpha):
        if not isinstance(beutler_alpha, float):
            try:
                beutler_alpha = float(beutler_alpha)
            except Exception:
                raise ValueError("'beutler_alpha' must be of type 'float'")
        if beutler_alpha < 0.0:
            raise ValueError("'beutler_alpha' must be >= 0")
        self._beutler_alpha = beutler_alpha

    @property
    def beutler_fix_epsilon(self):
        return self._beutler_fix_epsilon

    @beutler_fix_epsilon.setter
    def beutler_fix_epsilon(self, beutler_fix_epsilon):
        if not isinstance(beutler_fix_epsilon, bool):
            raise TypeError("'beutler_fix_epsilon' must be of type 'bool'")
        self._beutler_fix_epsilon = beutler_fix_epsilon

    @property
    def use_backup(self):
        return self._use_backup

    @use_backup.setter
    def use_backup(self, use_backup):
        if not isinstance(use_backup, bool):
            raise ValueError("'use_backup' must be of type 'bool'")
        self._use_backup = use_backup

    @property
    def somd1_compatibility(self):
        return self._somd1_compatibility

    @somd1_compatibility.setter
    def somd1_compatibility(self, somd1_compatibility):
        if not isinstance(somd1_compatibility, bool):
            raise ValueError("'somd1_compatibility' must be of type 'bool'")
        self._somd1_compatibility = somd1_compatibility

    @property
    def pert_file(self):
        return self._pert_file

    @pert_file.setter
    def pert_file(self, pert_file):
        import os

        if pert_file is not None and not isinstance(pert_file, str):
            raise TypeError("'pert_file' must be of type 'str'")

        if pert_file is not None and not os.path.exists(pert_file):
            raise ValueError(f"Perturbation file does not exist: {pert_file}")

        self._pert_file = pert_file

    @property
    def auto_fix_minimise(self):
        return self._auto_fix_minimise

    @auto_fix_minimise.setter
    def auto_fix_minimise(self, auto_fix_minimise):
        if not isinstance(auto_fix_minimise, bool):
            raise ValueError("'auto_fix_minimise' must be of type 'bool'")
        self._auto_fix_minimise = auto_fix_minimise

    @property
    def save_crash_report(self):
        return self._save_crash_report

    @save_crash_report.setter
    def save_crash_report(self, save_crash_report):
        if not isinstance(save_crash_report, bool):
            raise ValueError("'save_crash_report' must be of type 'bool'")
        self._save_crash_report = save_crash_report

    @property
    def save_energy_components(self):
        return self._save_energy_components

    @save_energy_components.setter
    def save_energy_components(self, save_energy_components):
        if not isinstance(save_energy_components, bool):
            raise ValueError("'save_energy_components' must be of type 'bool'")
        self._save_energy_components = save_energy_components

    @property
    def save_xml(self):
        return self._save_xml

    @save_xml.setter
    def save_xml(self, save_xml):
        if not isinstance(save_xml, bool):
            raise ValueError("'save_xml' must be of type 'bool'")
        self._save_xml = save_xml

    @property
    def page_size(self):
        return self._page_size

    @page_size.setter
    def page_size(self, page_size):
        if page_size is not None:
            if not isinstance(page_size, int):
                try:
                    page_size = int(page_size)
                except:
                    raise ValueError("'page_size' must be of type 'int'")

            if page_size < 1:
                raise ValueError("'page_size' must be greater than 0")

        self._page_size = page_size

    @property
    def timeout(self):
        return self._timeout

    @timeout.setter
    def timeout(self, timeout):
        if not isinstance(timeout, str):
            raise TypeError("'timeout' must be of type 'str'")

        from sire.units import second

        try:
            t = _sr.u(timeout)
        except:
            raise ValueError(
                f"Unable to parse 'timeout' as a Sire GeneralUnit: {timeout}"
            )

        if t.value() != 0 and not t.has_same_units(second):
            raise ValueError("'timeout' units are invalid.")

        self._timeout = t

    @property
    def num_energy_neighbours(self):
        return self._num_energy_neighbours

    @num_energy_neighbours.setter
    def num_energy_neighbours(self, num_energy_neighbours):
        if num_energy_neighbours is not None:
            if not isinstance(num_energy_neighbours, int):
                try:
                    num_energy_neighbours = int(num_energy_neighbours)
                except:
                    raise ValueError("'num_energy_neighbours' must be of type 'int'")
        self._num_energy_neighbours = num_energy_neighbours

    @property
    def null_energy(self):
        return self._null_energy

    @null_energy.setter
    def null_energy(self, null_energy):
        if not isinstance(null_energy, str):
            raise TypeError("'null_energy' must be of type 'str'")

        from sire.units import kcal_per_mol

        try:
            e = _sr.u(null_energy)
        except:
            raise ValueError(
                f"Unable to parse 'null_energy' as a Sire GeneralUnit: {null_energy}"
            )

        if e.value() != 0 and not e.has_same_units(kcal_per_mol):
            raise ValueError("'null_energy' units are invalid.")

        self._null_energy = e

    @property
    def output_directory(self):
        return self._output_directory

    @output_directory.setter
    def output_directory(self, output_directory):
        if not isinstance(output_directory, _Path):
            try:
                output_directory = _Path(output_directory)
            except Exception as e:
                raise ValueError(f"Could not convert output path. {e}")
        # Directory creation and logger setup are deferred until the runner
        # is created (see _setup_output_directory), since this setter can be
        # called multiple times via the Python API (e.g. before the user
        # overrides the default) and doing it here would create stale
        # directories and duplicate logger sinks.
        self._output_directory = output_directory

    def _setup_output_directory(self):
        """
        Internal method to create the output directory (if needed) and
        configure the logger to write to it. Called once a runner is
        created, by which point the user's final choice of output
        directory is known.
        """

        output_directory = self._output_directory

        if not output_directory.exists() or not output_directory.is_dir():
            try:
                output_directory.mkdir(parents=True, exist_ok=True)
            except:
                raise ValueError(
                    f"Output directory {output_directory} does not exist and cannot be created"
                )

        self._reset_logger(_logger)

    @property
    def write_config(self):
        return self._write_config

    @write_config.setter
    def write_config(self, write_config):
        if not isinstance(write_config, bool):
            raise ValueError("'write_config' must be of type 'bool'")
        self._write_config = write_config

    @property
    def log_level(self):
        return self._log_level

    @log_level.setter
    def log_level(self, log_level):
        if not isinstance(log_level, str):
            raise TypeError("'log_level' must be of type 'str'")
        log_level = log_level.lower().replace(" ", "")
        if log_level not in self._choices["log_level"]:
            raise ValueError(
                f"Log level not recognised. Valid log levels are: {', '.join(self._choices['log_level'])}"
            )
        # Do logging setup here for use in the rest of the config and all other modules.
        import sys

        _logger.remove()
        _logger.add(sys.stderr, level=log_level.upper(), enqueue=True)
        self._log_level = log_level

    @property
    def log_file(self):
        return self._log_file

    @log_file.setter
    def log_file(self, log_file):
        if log_file is not None and not isinstance(log_file, str):
            raise TypeError("'log_file' must be of type 'str'")
        # Can't add the logfile to the logger here as we don't know the output directory yet.
        self._log_file = log_file

    @property
    def overwrite(self):
        return self._overwrite

    @overwrite.setter
    def overwrite(self, overwrite):
        if not isinstance(overwrite, bool):
            raise ValueError("'overwrite' must be of type 'bool'")
        self._overwrite = overwrite

    @staticmethod
    def _to_hex(obj):
        """
        Internal method to serialise a Sire object to a hex string representation
        for storage in the YAML config file.

        Parameters
        ----------

        obj: object
            The Sire object to serialise.

        Returns
        --------

        hex:
            The hex string representation of the Sire object.
        """

        from sire.stream import save
        from sire.legacy.Qt import QByteArray

        try:
            hex = QByteArray(save(obj)).to_hex().data()
        except Exception as e:
            raise ValueError(f"Unable to serialise object: {e}")

        return hex

    @staticmethod
    def _from_hex(hex):
        """
        Internal method to deserialise a Sire object from a hex string representation.

        Parameters
        ----------

        hex: str
            The hex string representation of the Sire object.

        Returns
        -------

        obj:
            The deserialised Sire object.
        """
        from sire.stream import load
        from sire.legacy.Qt import QByteArray

        try:
            # Convert StringProperty to string.
            try:
                hex = hex.value()
            except Exception:
                pass
            hex_byte_arrary = QByteArray.from_raw_data(hex, len(hex))
            obj = load(QByteArray.from_hex(hex_byte_arrary))
        except Exception as e:
            raise ValueError(f"Unable to deserialise object: {e}")

        return obj

    @classmethod
    def _from_string(cls, string, name, hint=""):
        """
        Internal method to deserialise a Sire object from a string, which can
        either be the path to a stream file, or the hex string representation
        of the serialised object.

        Parameters
        ----------

        string: str
            The path to a stream file, or a hex string representation of the
            Sire object.

        name: str
            The name of the option being set, used for error messages.

        hint: str
            An additional clause appended to the error message, e.g. listing
            the keywords that the option also accepts.

        Returns
        -------

        obj:
            The deserialised Sire object.
        """
        from pathlib import Path as _Path

        # Work out whether this is a path to an existing file. A hex string can
        # exceed the maximum filename length, which raises rather than simply
        # returning False on some platforms.
        try:
            is_file = _Path(string).is_file()
        except Exception:
            is_file = False

        if is_file:
            from sire.stream import load

            try:
                return load(string)
            except Exception as e:
                raise ValueError(
                    f"Unable to load '{name}' from stream file '{string}': {e}"
                )
        else:
            try:
                return cls._from_hex(string)
            except Exception:
                raise ValueError(
                    f"Unable to interpret '{name}'. Expected the path to a Sire "
                    f"stream file, or a hex string of a serialised object{hint}."
                )

    def __getstate__(self):
        """
        Hex-encode the same fields that to_yaml()/from_yaml() already
        hex-encode (currently 'restraints' and 'lambda_schedule'), since
        these legacy Sire objects are not guaranteed to have native pickle
        support. This is needed so that a Config holding these can be sent
        to a spawned worker process, e.g. via
        concurrent.futures.ProcessPoolExecutor.
        """
        state = self.__dict__.copy()
        if state.get("_restraints") is not None:
            state["_restraints"] = [
                self._to_hex(restraint) for restraint in state["_restraints"]
            ]
        if state.get("_lambda_schedule") is not None:
            state["_lambda_schedule"] = self._to_hex(state["_lambda_schedule"])
        return state

    def __setstate__(self, state):
        """Reverse the hex-encoding performed in __getstate__."""
        if state.get("_restraints") is not None:
            state["_restraints"] = [
                self._from_hex(restraint) for restraint in state["_restraints"]
            ]
        if state.get("_lambda_schedule") is not None:
            state["_lambda_schedule"] = self._from_hex(state["_lambda_schedule"])
        self.__dict__.update(state)

    @classmethod
    def _create_parser(cls):
        """
        Internal method to create a argparse parser for the config object.
        """

        import argparse
        import inspect
        import re

        # Inspect the signature to get the parameters.
        sig = inspect.signature(Config.__init__)
        params = sig.parameters
        params = {
            key: value
            for key, value in params.items()
            if key not in ["self", "args", "kwargs"]
        }

        # Get the docstring.
        doc = inspect.getdoc(Config.__init__).split("\n")

        # Create a dictionary to map the parameter name to the help string.
        help = {}

        # Loop to find the docstring for each parameter.
        for param in params:
            found_param = False
            string = ""

            # Loop over all lines in the docstring until we find the parameter.
            for line in doc:
                line = line.strip()
                if re.match(rf"{re.escape(param)}\s*:", line):
                    found_param = True
                elif found_param:
                    if line == "":
                        found_param = False
                        break
                    else:
                        string += f" {line}"

            # Store the help string for this parameter.
            help[param] = string

        # Initialise the parser.
        parser = argparse.ArgumentParser(
            description="SOMD2: GPU accelerated alchemical free-energy engine.",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )

        # Add a YAML config file option.
        parser.add_argument(
            "--config",
            type=str,
            required=False,
            help="YAML config file path. Other command-line options will override the config file.",
        )

        # Add the parameters.
        for param in sorted(params):
            # Convert underscores to hyphens for the command line.
            cli_param = param.replace("_", "-")

            # Get the type of the parameter. If None, then use str.
            typ = str if params[param].default is None else type(params[param].default)

            # Get the nargs for the parameter.
            if param in cls._nargs:
                nargs = cls._nargs[param]
            else:
                nargs = None

            # This parameter has choices.
            if param in cls._choices:
                # Other forms are also accepted, so advertise the choices in the
                # help text, but leave the validation to the setter.
                if param in cls._open_choices:
                    parser.add_argument(
                        f"--{cli_param}",
                        type=typ,
                        default=params[param].default,
                        metavar="{" + ",".join(cls._choices[param]) + "}",
                        help=help[param],
                        required=False,
                    )
                else:
                    parser.add_argument(
                        f"--{cli_param}",
                        type=typ,
                        default=params[param].default,
                        choices=cls._choices[param],
                        help=help[param],
                        required=False,
                    )
            # This is a standard parameter.
            else:
                if typ == bool:
                    parser.add_argument(
                        f"--{cli_param}",
                        action=argparse.BooleanOptionalAction,
                        default=params[param].default,
                        help=help[param],
                        required=False,
                    )
                else:
                    parser.add_argument(
                        f"--{cli_param}",
                        type=typ,
                        nargs=nargs,
                        default=params[param].default,
                        help=help[param],
                        required=False,
                    )

        return parser

    @property
    def restraint_search_time(self):
        return self._restraint_search_time

    @restraint_search_time.setter
    def restraint_search_time(self, restraint_search_time):
        if not isinstance(restraint_search_time, str):
            raise TypeError("'restraint_search_time' must be of type 'str'")

        from sire.units import picosecond

        try:
            t = _sr.u(restraint_search_time)
        except:
            raise ValueError(
                f"Unable to parse 'restraint_search_time' as a Sire GeneralUnit: {restraint_search_time}"
            )

        if not t.has_same_units(picosecond):
            raise ValueError("'restraint_search_time' units are invalid.")

        self._restraint_search_time = t

    @property
    def restraint_search_frequency(self):
        return self._restraint_search_frequency

    @restraint_search_frequency.setter
    def restraint_search_frequency(self, restraint_search_frequency):
        if not isinstance(restraint_search_frequency, str):
            raise TypeError("'restraint_search_frequency' must be of type 'str'")

        from sire.units import picosecond

        try:
            t = _sr.u(restraint_search_frequency)
        except:
            raise ValueError(
                f"Unable to parse 'restraint_search_frequency' as a Sire GeneralUnit: {restraint_search_frequency}"
            )

        if not t.has_same_units(picosecond):
            raise ValueError("'restraint_search_frequency' units are invalid.")

        self._restraint_search_frequency = t

    @property
    def restraint_search_receptor_selection(self):
        return self._restraint_search_receptor_selection

    @restraint_search_receptor_selection.setter
    def restraint_search_receptor_selection(self, restraint_search_receptor_selection):
        if restraint_search_receptor_selection is not None:
            if not isinstance(restraint_search_receptor_selection, str):
                raise TypeError(
                    "'restraint_search_receptor_selection' must be of type 'str'"
                )
        self._restraint_search_receptor_selection = restraint_search_receptor_selection

    @property
    def morse_hard_well_depth(self):
        return self._morse_hard_well_depth

    @morse_hard_well_depth.setter
    def morse_hard_well_depth(self, morse_hard_well_depth):
        self._morse_hard_well_depth = self._parse_well_depth(
            morse_hard_well_depth, "morse_hard_well_depth"
        )

    @property
    def morse_soft_well_depth(self):
        return self._morse_soft_well_depth

    @morse_soft_well_depth.setter
    def morse_soft_well_depth(self, morse_soft_well_depth):
        self._morse_soft_well_depth = self._parse_well_depth(
            morse_soft_well_depth, "morse_soft_well_depth"
        )

    @property
    def morse_soft_force_constant(self):
        return self._morse_soft_force_constant

    @morse_soft_force_constant.setter
    def morse_soft_force_constant(self, morse_soft_force_constant):
        if not isinstance(morse_soft_force_constant, str):
            raise TypeError("'morse_soft_force_constant' must be of type 'str'")

        from sire.units import angstrom, kcal_per_mol

        try:
            k = _sr.u(morse_soft_force_constant)
        except:
            raise ValueError(
                "Unable to parse 'morse_soft_force_constant' as a Sire "
                f"GeneralUnit: {morse_soft_force_constant}"
            )

        if not k.has_same_units(kcal_per_mol / (angstrom * angstrom)):
            raise ValueError("'morse_soft_force_constant' units are invalid.")

        self._morse_soft_force_constant = k

    @property
    def ml_model(self):
        return self._ml_model

    @ml_model.setter
    def ml_model(self, ml_model):
        import importlib.util
        import os

        if ml_model is not None:
            if not isinstance(ml_model, str):
                raise TypeError("'ml_model' must be of type 'str'")

            if ml_model.lower() in self._choices["ml_model"]:
                ml_model = ml_model.lower()
            elif not os.path.isfile(ml_model):
                target, _, function = ml_model.rpartition(":")

                if target.endswith(".py"):
                    found = os.path.isfile(target)
                else:
                    try:
                        found = bool(target) and (
                            importlib.util.find_spec(target) is not None
                        )
                    except (ImportError, ValueError):
                        found = False

                if not (found and function):
                    raise ValueError(
                        f"'ml_model' must be one of "
                        f"{', '.join(self._choices['ml_model'])}, the path to a "
                        "MACE model or a TorchScript EMLE model, or a factory "
                        f"'module:function' or 'file.py:function': {ml_model}"
                    )

        self._ml_model = ml_model

    @property
    def ml_emle_model(self):
        return self._ml_emle_model

    @ml_emle_model.setter
    def ml_emle_model(self, ml_emle_model):
        import os

        if ml_emle_model is not None:
            if not isinstance(ml_emle_model, str):
                raise TypeError("'ml_emle_model' must be of type 'str'")

            if not os.path.isfile(ml_emle_model):
                raise ValueError(f"'ml_emle_model' file doesn't exist: {ml_emle_model}")

        self._ml_emle_model = ml_emle_model

    @property
    def ml_selection(self):
        return self._ml_selection

    @ml_selection.setter
    def ml_selection(self, ml_selection):
        if ml_selection is not None:
            if not isinstance(ml_selection, str):
                raise TypeError("'ml_selection' must be of type 'str'")
            # Allow the whole molecule to be chosen from the command line.
            if ml_selection.strip().lower() == "none":
                ml_selection = None

        self._ml_selection = ml_selection

    @property
    def ml_embedding(self):
        return self._ml_embedding

    @ml_embedding.setter
    def ml_embedding(self, ml_embedding):
        if not isinstance(ml_embedding, str):
            raise TypeError("'ml_embedding' must be of type 'str'")

        ml_embedding = ml_embedding.lower().replace(" ", "")

        if ml_embedding not in self._choices["ml_embedding"]:
            raise ValueError(
                "'ml_embedding' not recognised. Valid options are: "
                f"{', '.join(self._choices['ml_embedding'])}"
            )

        self._ml_embedding = ml_embedding

    @property
    def ml_cutoff(self):
        return self._ml_cutoff

    @ml_cutoff.setter
    def ml_cutoff(self, ml_cutoff):
        if not isinstance(ml_cutoff, str):
            raise TypeError("'ml_cutoff' must be of type 'str'")

        from sire.units import angstrom

        try:
            c = _sr.u(ml_cutoff)
        except:
            raise ValueError(
                f"Unable to parse 'ml_cutoff' as a Sire GeneralUnit: {ml_cutoff}"
            )

        if not c.has_same_units(angstrom):
            raise ValueError("'ml_cutoff' units are invalid.")

        self._ml_cutoff = c

    @property
    def ml_switch_width(self):
        return self._ml_switch_width

    @ml_switch_width.setter
    def ml_switch_width(self, ml_switch_width):
        if isinstance(ml_switch_width, bool) or not isinstance(
            ml_switch_width, (int, float)
        ):
            raise TypeError("'ml_switch_width' must be of type 'float'")

        ml_switch_width = float(ml_switch_width)

        if not 0.0 <= ml_switch_width <= 1.0:
            raise ValueError("'ml_switch_width' must be between 0 and 1")

        self._ml_switch_width = ml_switch_width

    @property
    def ml_embedding_fraction(self):
        return self._ml_embedding_fraction

    @ml_embedding_fraction.setter
    def ml_embedding_fraction(self, ml_embedding_fraction):
        if isinstance(ml_embedding_fraction, bool) or not isinstance(
            ml_embedding_fraction, (int, float)
        ):
            raise TypeError("'ml_embedding_fraction' must be of type 'float'")

        ml_embedding_fraction = float(ml_embedding_fraction)

        if not 0.0 < ml_embedding_fraction < 0.5:
            raise ValueError("'ml_embedding_fraction' must be between 0 and 0.5")

        self._ml_embedding_fraction = ml_embedding_fraction

    @property
    def ml_cuda_graph(self):
        return self._ml_cuda_graph

    @ml_cuda_graph.setter
    def ml_cuda_graph(self, ml_cuda_graph):
        if not isinstance(ml_cuda_graph, bool):
            raise ValueError("'ml_cuda_graph' must be of type 'bool'")

        self._ml_cuda_graph = ml_cuda_graph

    @staticmethod
    def _parse_well_depth(value, name):
        """
        Internal helper to validate a Morse potential well depth.

        Parameters
        ----------

        value: str
            The well depth as a string, e.g. "150 kcal mol-1".

        name: str
            The name of the option, used in error messages.

        Returns
        -------

        well_depth: sire.units.GeneralUnit
            The parsed well depth.
        """
        if not isinstance(value, str):
            raise TypeError(f"'{name}' must be of type 'str'")

        from sire.units import kcal_per_mol

        try:
            de = _sr.u(value)
        except:
            raise ValueError(f"Unable to parse '{name}' as a Sire GeneralUnit: {value}")

        if not de.has_same_units(kcal_per_mol):
            raise ValueError(f"'{name}' units are invalid.")

        return de

    def _reset_logger(self, logger):
        """
        Internal method to reset the logger.

        Removes any existing sinks and re-adds them based on the current
        config state. Used both when a parallel process is spawned, and
        when the output directory is finalised for the main process.
        """

        import sys

        logger.remove()
        logger.add(sys.stderr, level=self.log_level.upper(), enqueue=True)
        if self.log_file is not None and self.output_directory is not None:
            log_path = self.output_directory / self.log_file
            logger.add(log_path, level=self.log_level.upper())
            logger.debug(f"Logging to {log_path}")
