<p align="center">
    <picture align="center">
        <img alt="SOMD2" src="./.img/somd2.png" width="50%"/>
    </picture>
</p>

# SOMD2

[![GitHub Actions](https://github.com/openbiosim/somd2/actions/workflows/devel.yaml/badge.svg)](https://github.com/openbiosim/somd2/actions/workflows/devel.yaml)
[![Conda Version](https://anaconda.org/openbiosim/somd2/badges/downloads.svg)](https://anaconda.org/openbiosim/somd2)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

Open-source GPU accelerated molecular dynamics engine for alchemical free-energy
simulations. Built on top of [Sire](https://github.com/OpenBioSim/sire) and
[OpenMM](https://github.com/openmm/openmm).

<a id="features"></a>

## ✨ Features

- 🧬 **[Perturbations](#lambda-schedules)**: relative binding free energies,
  [absolute binding free energies](#absolute-binding-free-energies),
  [ring-breaking](#ring-breaking-perturbations),
  [charge-change](#charge-change-perturbations), and protein mutations.
- 🔁 **[Replica exchange](#replica-exchange)**: Hamiltonian replica exchange
  between λ windows.
- 🎯 **[Adaptive replica exchange](#adaptive-replica-exchange)**: sampling
  concentrated on the λ windows that are slowest to converge.
- 🌱 **[Multi-conformational seeding](#multi-conformational-seeding)**: windows
  near λ = 1 start from an equilibrated λ = 1 system.
- 🌡️ **[REST2](#rest2)**: replica exchange with solute scaling.
- 💧 **[GCMC](#gcmc)**: grand canonical Monte Carlo water sampling.
- 🔄 **[Terminal ring flips](#terminal-ring-flip-monte-carlo)**: Monte Carlo
  moves to improve sampling of terminal aromatic rings.
- 👻 **[Ghost atom modifications](#ghost-atom-modifications)**: modification of
  ghost atom bonded terms to avoid spurious coupling to the physical system.
- 🖥️ **[Multiple GPUs](#running-somd2-using-one-or-more-gpus)**: λ windows are
  distributed across the available devices, with optional
  [oversubscription](#gpu-oversubscription).
- 💾 **[Restarts](#restarting)**: simulations are checkpointed and can be
  continued from their output directory, e.g. after a crash or a job time
  limit, or to extend an existing simulation.
- 🎛️ **[PME tuning](#pme-tuning)**: automatic choice of the smallest PME grid
  that meets the requested accuracy, for faster simulations on CUDA and OpenCL.
- 🚀 **[NVIDIA cuPotential](#nvidia-cupotential)**: experimental support for
  NVIDIA's accelerated PME, integrator and barostat.
- 🧠 **[ML potentials](#ml-potentials)**: the intramolecular energy of the
  perturbed molecule from a machine learning potential, with mechanical or
  electrostatic embedding.
- 📊 **[Viewer](#viewer)**: a web page for monitoring simulations as they run
  and analysing their results.
- 📋 **[Command-line summary](#summary-from-the-command-line)**: the progress
  and free energies of a campaign as tables, CSV or JSON, without the viewer.

<a id="installation"></a>

## 📦 Installation

<a id="conda-package"></a>

### 🐍 Conda package

Install `somd2` directly from the `openbiosim` channel:

```
conda install -c conda-forge -c openbiosim somd2
```

Or, for the development version:

```
conda install -c conda-forge -c openbiosim/label/dev somd2
```

> [!NOTE]
> The README on the [`devel`](https://github.com/OpenBioSim/somd2/tree/devel)
> branch describes the development version, so during a development cycle it
> may mention features that aren't yet in the latest release. The README on the
> [`main`](https://github.com/OpenBioSim/somd2/tree/main) branch matches the
> latest release.

<a id="installing-from-source-standalone"></a>

### 🛠️ Installing from source (standalone)

To install from source using [pixi](https://pixi.sh), which will
automatically create an environment with all required dependencies
(including pre-built [Sire](https://github.com/OpenBioSim/sire),
[BioSimSpace](https://github.com/OpenBioSim/biosimspace),
[Ghostly](https://github.com/OpenBioSim/ghostly), and
[Loch](https://github.com/OpenBioSim/loch)):

```
git clone https://github.com/openbiosim/somd2
cd somd2
pixi install
pixi shell
pip install -e .
```

<a id="installing-from-source-full-openbiosim-development"></a>

### 🧰 Installing from source (full OpenBioSim development)

If you are developing across the full OpenBioSim stack, first install
[Sire](https://github.com/OpenBioSim/sire) from source by following the
instructions [here](https://github.com/OpenBioSim/sire#installation), then
activate its pixi environment:

```
pixi shell --manifest-path /path/to/sire/pixi.toml -e dev
```

You may also need to install other packages from source, e.g.
[BioSimSpace](https://github.com/OpenBioSim/biosimspace),
[Ghostly](https://github.com/OpenBioSim/ghostly), and
[Loch](https://github.com/OpenBioSim/loch):

```
pip install -e /path/to/biosimspace
pip install -e /path/to/ghostly
pip install -e /path/to/loch
```

Then install `somd2` into the environment:

```
pip install -e .
```

> [!IMPORTANT]
> Pixi does not run conda post-link scripts, so the `ocl-icd-system`
> symlink needed for OpenCL won't be created automatically. After
> creating the environment (or after a pixi update), run the following
> to fix this:
>
> ```bash
> pixi shell
> ln -sfn /etc/OpenCL/vendors "${CONDA_PREFIX}/etc/OpenCL/vendors/ocl-icd-system"
> ```

<a id="checking-the-installation"></a>

### ✅ Checking the installation

You should now have a `somd2` executable in your path. To check, run:

```
somd2 --help
```

<a id="keeping-up-to-date"></a>

### 🔃 Keeping up to date

During a development cycle the OpenBioSim packages are pinned only to a
`YYYY.N.0.dev` version, not to a specific build. `somd2` and its dependencies
therefore need to be kept in sync, so always update the whole stack together
rather than `somd2` alone.

For a conda install, update everything in one go:

```
conda update -c conda-forge -c openbiosim/label/dev sire biosimspace ghostly loch somd2
```

For a standalone pixi install, pull the latest `somd2` and refresh the
pre-built dependencies:

```
git pull
pixi update
```

For a full source install, `git pull` in *every* repository you have installed
(`sire`, `biosimspace`, `ghostly`, `loch` and `somd2`), not just `somd2`. Since
`sire` is compiled, you will also need to rebuild it.

<a id="development"></a>

## 👩‍💻 Development

Pre-commit hooks are used to ensure consistent code formatting and linting.
To set up pre-commit in your development environment:

```
pixi shell -e dev
pre-commit install
```

This will run [ruff](https://docs.astral.sh/ruff/) formatting and linting
checks automatically on each commit. To run the checks manually against all
files:

```
pre-commit run --all-files
```

<a id="running-the-tests"></a>

### 🧪 Running the tests

The tests can be run from the root of the repository with:

```
python -m pytest tests
```

Tests that need a GPU, e.g. those for GCMC, are skipped unless
`CUDA_VISIBLE_DEVICES` is set. The GCMC kernels are compiled when they are
first used, so `nvcc` must also be in your `PATH`, or be given with the
`PYCUDA_NVCC` environment variable. For example, with CUDA installed in
`/opt/cuda`:

```
CUDA_VISIBLE_DEVICES=0 PATH=/opt/cuda/bin:$PATH python -m pytest tests
```

Packages are only published once the tests have passed, so this is only needed
when developing SOMD2.

<a id="usage"></a>

## 🚀 Usage

To run an alchemical free-energy simulation, you first need a stream file
containing the *perturbable* system of interest. This can be created with
[BioSimSpace](https://github.com/OpenBioSim/biosimspace), e.g. by following its
[hydration free energy tutorial](https://biosimspace.openbiosim.org/tutorials/hydration_freenrg.html),
then saved with:

```python
import BioSimSpace as BSS

BSS.Stream.save(system, "perturbable_system")
```

For absolute binding free energies, the system can instead be created directly
with Sire, as described [below](#absolute-binding-free-energies). You can then
run a simulation with:

```
somd2 perturbable_system.bss
```

The help message provides information on all of the supported options, along
with their default values. Options can be specified on the command line, or
using a YAML configuration file, passed with the `--config` option. Any options
explicitly set on the command line will override those set via the config file.

An example perturbable system, for an ethane to methanol perturbation in
solvent, can be found [here](https://sire.openbiosim.org/m/merged_molecule.s3.bz2).
It is compressed with `bzip2`, so must be extracted before use.

A larger collection of input files and end-to-end tutorials, covering everything
from a simple charge-change validation system to full case studies, can be found
in the [somd2_examples](https://github.com/OpenBioSim/somd2_examples) repository.

<a id="running-somd2-using-one-or-more-gpus"></a>

### 🖥️ Running SOMD2 using one or more GPUs

To run on GPUs, list the devices in the relevant environment variable. This is
always required, since SOMD2 finds the devices to run on from the variable
itself. For example, to run on 4 CUDA GPUs, set `CUDA_VISIBLE_DEVICES=0,1,2,3`.
For OpenCL and HIP, use `OPENCL_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES`
instead.

SOMD2 uses `--platform auto` by default, which selects the first platform
registered by OpenMM in order of preference: CUDA, OpenCL, HIP, Metal,
Reference, then CPU. If detection fails, or you want a specific platform, use
the `--platform` option, e.g. `--platform cuda`.

The λ windows are distributed across all of the listed devices automatically.
To use fewer of them, set `--max-gpus`, e.g. `--max-gpus 2` with
`CUDA_VISIBLE_DEVICES` set as above restricts SOMD2 to GPUs 0 and 1.

<a id="gpu-oversubscription"></a>

### 🖥️ GPU oversubscription

If you have an NVIDIA GPU that supports the multi-process service (MPS), you can
oversubscribe the GPU to run multiple OpenMM contexts on the same GPU at once,
increasing the throughput of your simulation. To do this, you will need to first
enable MPS by running the following command:

```
nvidia-cuda-mps-control -d
```

The number of contexts that can be run in parallel is then controlled by the
`--oversubscription-factor` option, which defaults to 1.

More details on MPS, including tuning options, can be found in the following
[technical blog](https://developer.nvidia.com/blog/maximizing-openmm-molecular-dynamics-throughput-with-nvidia-multi-process-service/).

<a id="equilibration"></a>

## ⏳ Equilibration

Each λ window can be equilibrated after minimisation, which is off by default.
Use `--equilibration-time` to set how long for, e.g. `--equilibration-time
100ps`. Equilibration uses a timestep of 2 fs by default, set with
`--equilibration-timestep`. No energies or frames are saved during
equilibration, and it doesn't count towards the `--runtime`. Only simulations
starting from scratch are equilibrated, not restarts.

Passing multiple values to `--equilibration-time` gives each λ window its own
time, e.g. `--equilibration-time 0ps 100ps 100ps 0ps` for four windows, which
can be used to equilibrate only the windows that need it. The number of values
must match the number of λ windows, and windows with a time of zero are not
equilibrated.

For [replica exchange](#replica-exchange) simulations, setup can be sped up
with `--chain-equilibration`, which starts each window from a neighbour that
has already been set up. The windows set up in the first parallel batch, which
are spread across λ, are minimised and equilibrated from the input system as
usual. Every other window starts from the equilibrated state of the closest
one already set up, skips minimisation, and is equilibrated for a fraction of
the `--equilibration-time`, set with `--chain-equilibration-scale`, which
defaults to 0.25. Without equilibration, each window is instead minimised from
its neighbour's minimised state. When `--perturbed-system` is used, windows
only start from neighbours seeded from the same end state. Starting windows
from similar structures may need longer production sampling to decorrelate,
so this is best suited to quick calculations. It can't be combined with a
separate `--equilibration-time` for each window.

<a id="restarting"></a>

## 💾 Restarting

A simulation can be continued from the files in its output directory using the
`--restart` option:

```
somd2 perturbable_system.bss --restart --output-directory output
```

Each λ window (or replica) resumes from its most recent checkpoint. Restarting
requires the `config.yaml` file in the output directory, which records the
configuration of the original run so that the new one can be validated against
it. It is always written, unless `--no-write-config` is passed.

Only a limited set of options may be changed on restart. Broadly, anything that
would change the perturbation or the Hamiltonian is fixed, whereas options
controlling how long to run for, what to write out, and which hardware to use
can be varied. The most useful of these is `--runtime`, which allows a completed
simulation to be extended. SOMD2 will tell you which option is at fault if you
change one that isn't allowed.

> [!TIP]
> If the most recent checkpoint files are incomplete or corrupt, for example
> when recovering from a crash, pass `--use-backup` to restart from the last
> but one checkpoint instead.

<a id="hydrogen-mass-repartitioning"></a>

## ⚖️ Hydrogen mass repartitioning

By default SOMD2 applies hydrogen mass repartitioning (HMR), scaling hydrogen
masses by the factor given by `--h-mass-factor` (default 1.5). This is what
allows the default `--timestep` of 4 fs.

If the masses of your input system have already been repartitioned, or you want
to use a different repartitioning scheme, pass `--no-hmr` so that the masses of
the input system are used as they are.

> [!CAUTION]
> A 4 fs timestep is not stable without repartitioning, so if you disable HMR
> you will need to reduce `--timestep` accordingly, or supply a system that has
> already been repartitioned.

<a id="pme-tuning"></a>

## 🎛️ PME tuning

The PME parameters that OpenMM chooses from the Ewald error tolerance often use
a finer reciprocal-space grid than is needed for the requested accuracy. On the
CUDA and OpenCL platforms SOMD2 therefore tunes the PME parameters at the start
of a simulation, choosing the smallest grid, and the splitting parameter for it,
that is at least as accurate as the parameters OpenMM chooses from SOMD2's
error tolerance (see `--pme-tolerance` below). This takes tens of
seconds, and the chosen parameters and their relative force error are logged.
The speedup depends on the system and cutoff, and is largest at shorter cutoffs,
such as the default of 9 Å, where more of the work is done on the grid.

The tuned parameters are saved to `pme_parameters.yaml` in the output directory
and reused when the simulation is restarted, including on different hardware.
Restarts of simulations that were run without tuning carry on using the default
parameters.

Tuning can be disabled with `--no-tune-pme`. The accuracy that tuning must match
is set by the Ewald error tolerance, `--pme-tolerance` (default 1e-4), so a
looser tolerance allows a coarser grid. Alternatively, the PME parameters can
be set explicitly with either `--pme-grid`, the grid size, or `--pme-spacing`,
the maximum grid spacing, e.g. `--pme-spacing "0.12 nm"`, optionally along with
`--pme-alpha`, the splitting parameter in inverse nanometers. If `--pme-alpha`
isn't set it is derived from the tolerance. Tuning is skipped when any of these
are set.

<a id="nvidia-cupotential"></a>

## 🚀 NVIDIA cuPotential

SOMD2 has experimental support for the
[NVIDIA cuPotential](https://github.com/NVIDIA/cuPotential) OpenMM plugin,
which replaces OpenMM's PME nonbonded force, Langevin middle integrator and
Monte Carlo barostat with faster equivalents. This needs a version of Sire
built with cuPotential support. See the
[Sire installation instructions](https://github.com/OpenBioSim/sire/tree/devel#experimental-nvidia-cupotential-support)
for how to build it, and for a caveat about the plugin's performance for
alchemical simulations. To enable it, use `--cupotential`, e.g.:

```
somd2 perturbable_system.bss --cupotential
```

This requires the CUDA platform, PME, and single or mixed precision.
cuPotential chooses its own PME parameters, so [PME tuning](#pme-tuning) is
skipped, and it uses a fixed `--pme-tolerance` of 5e-4. Its integrator and
barostat are used with the default `langevin_middle` integrator, otherwise only
the nonbonded force is replaced.

cuPotential's integrator only supports rigid water and groups of one to three
hydrogens constrained to a central atom with the same length. With the default
`--perturbable-constraint h_bonds_not_heavy_perturbed`, a perturbed hydrogen on,
e.g., a methyl group has a different, lambda-dependent constraint length. Sire
then warns and uses OpenMM's integrator and barostat instead, with cuPotential's
nonbonded force. To keep cuPotential's integrator for such perturbations, use
`--perturbable-constraint h_bonds_not_perturbed`, which leaves the bonds to
perturbed hydrogens unconstrained.

<a id="ml-potentials"></a>

## 🧠 ML potentials

SOMD2 can replace the force field with a machine learning (ML) potential for
the intramolecular energy of the perturbable molecule, for relative and
absolute free energies. The energy at λ is then

```
E(λ) = (1 - λ) E_ML(A) + λ E_ML(B) + E_MM(λ)
```

where `E_ML(A)` and `E_ML(B)` are the ML energies of the two end states of the
perturbable molecule, each evaluated on the atoms that are real in that state,
and `E_MM(λ)` is the MM energy of everything else, including the interactions
between the perturbable molecule and its environment, which are perturbed with
the usual soft-core potentials and λ schedules. The MM angle, torsion and
intramolecular non-bonded terms between real atoms are removed in each end
state, while those that hold the ghost atoms in place are kept. The bonds are
kept, so that bonds to hydrogen are constrained as for an MM simulation, but
those between real atoms have no energy.

To use a standard model, e.g. ANI-2x:

```
somd2 perturbable_system.bss --ml-model ani2x
```

The standard models are `ani2x`, and `mace-off23-small`, `mace-off23-medium`
and `mace-off23-large`. They need
[emle-engine](https://github.com/chemle/emle-engine), and MACE also needs
`mace-torch`. ML potentials require a Linux version of Sire built with the
OpenMM CUDA platform, the CUDA platform, and aren't yet supported with GCMC,
REST2 or `--swap-end-states`. The model is captured in a CUDA graph unless
`--no-ml-cuda-graph` is used. For the best performance, set
`SIRE_SHARED_CUDA_CONTEXT=1` before running SOMD2, so that OpenMM shares
PyTorch's CUDA context.

### Embedding

By default the perturbable molecule interacts electrostatically with its
environment through its MM charges, i.e. mechanical embedding. With
`--ml-embedding electrostatic`, the EMLE models, i.e. all but those from a
[factory](#custom-models), use
[EMLE](https://github.com/chemle/emle-engine) electrostatic embedding at the
end states:

```
somd2 perturbable_system.bss --ml-model ani2x --ml-embedding electrostatic
```

Switching on the electrostatic embedding of appearing atoms while their
Lennard-Jones interactions are soft would let solvent atoms overlap them, so
instead a stage is added at either end of the λ schedule. In the first stage,
λ = 0 is the reference state with electrostatic embedding and no MM charges on
the perturbable molecule, and the embedding is switched off while its MM charges
are switched on. The original stages then use mechanical embedding, and a last
stage switches the electrostatic embedding back on in the perturbed state. Each
of these stages takes the fraction of the λ range set by
`--ml-embedding-fraction`, 0.1 by default, and the original stages take the
rest. Use enough λ windows to sample them, since the change from mechanical to
electrostatic embedding can be large. With the `annihilate` and `decouple`
schedules, only the first stage is added, since the molecule is decoupled from
its environment at λ = 1. The `--ml-cutoff` and `--ml-switch-width` options set
the cutoff for the embedding, and the width of the region in which the MM
charges are switched off before it, as a fraction of the cutoff.

### Model files

`--ml-model` can also be the path to a model file. A MACE model file, with the
`.model` extension, is used in the same way as the MACE-OFF models. The EMLE
model that `ani2x` and MACE models use for electrostatic embedding can be set
with `--ml-emle-model`:

```
somd2 perturbable_system.bss --ml-model mace.model --ml-emle-model emle.mat --ml-embedding electrostatic
```

Any other file is loaded as a
[TorchScript](https://pytorch.org/docs/stable/jit.html) EMLE model, e.g. one
saved with:

```python
import torch
from emle.models import ANI2xEMLE

torch.jit.save(torch.jit.script(ANI2xEMLE(emle_model="emle.mat")), "model.pt")
```

This needs a version of emle-engine that includes
[#127](https://github.com/chemle/emle-engine/pull/127), whose models keep their
`_is_emle` attribute when scripted.

### Custom models

`--ml-model` can also be a factory, `file.py:function` or `module:function`,
where `function` takes a PyTorch device and returns the model on that device.
SOMD2 imports it and creates a model for each λ window on its GPU. The model is
called once per step with both end states of the perturbable molecule as a
batch, with the arguments:

- `numbers`: the atomic numbers of the atoms of the perturbable molecule, with
  shape `(2, N)`. Ghost atoms have an atomic number of zero, and the model must
  ignore them.
- `charges_mm`: the charges of the MM atoms in each end state, e.g. of
  alchemical ions, in units of the electron charge, with shape `(2, M)`.
- `xyz_qm`: the positions of the atoms of the perturbable molecule in Ångström,
  with shape `(2, N, 3)`.
- `xyz_mm`: the positions of the MM atoms in Ångström, with shape `(2, M, 3)`.
  With mechanical embedding there are no MM atoms, so `M` is zero. Otherwise
  every MM atom is passed, so the model must apply its own cutoff, and re-image
  the MM atoms around the perturbable molecule.
- `cell`: the periodic box vectors in Ångström, with shape `(3, 3)`, or `None`
  for a system that isn't periodic.

It returns the energy of each end state in kJ/mol, differentiable with respect
to the positions: either the energies with shape `(2,)`, or, for electrostatic
embedding, the in vacuo energies followed by one or more rows of embedding
energies, with shape `(K, 2)`. SOMD2 computes the forces from these. The model
is also called once for each element with a single atom at the origin and no MM
atoms, and the sum of these energies over each end state's real atoms is
subtracted from its energy, which only shifts the free energy by a constant that
cancels between the legs of a free energy cycle. To be captured in a CUDA graph,
the model must not synchronise with the host, e.g. by calling `.item()`. Unlike
the EMLE models, a model from a factory isn't passed the total charge of each
end state.

For example, a factory for ANI-2x from
[TorchANI](https://github.com/aiqm/torchani) with mechanical embedding, saved
as `ani2x.py`:

```python
import torch
import torchani


class ANI2x(torch.nn.Module):
    """ANI-2x for the end states of a perturbable molecule, in kJ/mol."""

    def __init__(self):
        super().__init__()
        self._model = torchani.models.ANI2x(periodic_table_index=True)

    def forward(self, numbers, charges_mm, xyz_qm, xyz_mm, cell=None):
        # TorchANI marks padding atoms, here the ghost atoms, with -1.
        species = torch.where(numbers > 0, numbers, -1)
        energies = self._model((species, xyz_qm.float())).energies
        return 2625.499639479 * energies.double()


def create(device):
    return ANI2x().to(device)
```

which is then used with:

```
somd2 perturbable_system.bss --ml-model ani2x.py:create
```

The ML model is the only thing that holds the real atoms of the perturbable
molecule together, apart from the constraints on bonds to hydrogen, so it must
be a full intramolecular potential.

<a id="replica-exchange"></a>

## 🔁 Replica exchange

SOMD2 supports Hamiltonian replica exchange (HREX) simulations, which can be
enabled using the `--replica-exchange` option. By default, a dynamics context is
created up-front for every replica, so replica exchange is memory intensive and
best suited to multi-GPU nodes.

The GPUs can also be oversubscribed, i.e. run more than one replica at a time,
using the `--oversubscription-factor` option, e.g. a value of 2 runs 2 replicas
on each GPU at once. This requires the NVIDIA multi-process service (MPS) to be
enabled. See [GPU oversubscription](#gpu-oversubscription) above.

If the replicas you want don't fit in GPU memory, use the `--max-contexts`
option to cap the number of contexts that are created. Each context is then
re-used to propagate several replicas per cycle, changing its λ value as it
goes, so the number of replicas is no longer limited by memory. For example,
`--num-lambda 24 --max-contexts 4` runs 24 replicas using the memory of 4. This
costs some performance, since the replicas sharing a context run one after
another rather than at the same time, so only use it when one context per
replica won't fit. When contexts are re-used, `--frame-frequency` must equal
`--checkpoint-frequency`.

For optimal performance, it is recommended that the number of contexts, i.e. the
number of replicas, or `--max-contexts` if it is set, be a multiple of the number
of GPUs, and no smaller than the number of GPUs multiplied by the
oversubscription factor. SOMD2 will warn you if this isn't the case.

Changing the λ value of a context requires it to be reinitialised whenever a
constrained bond length actually perturbs with λ, which is slow. This is a
limitation of OpenMM rather than of the approach, and a fix is being discussed
[here](https://github.com/openmm/openmm/issues/5439). In the meantime, if this
overhead is significant, pass `--no-update-constraints` to freeze the
constrained bond lengths at those of a single λ value, chosen with
`--constraint-lambda-index`. Both options are ignored unless contexts are being
re-used.

The swap frequency for replica exchange is controlled by the
`--energy-frequency` option: the energies of all replicas are computed at this
frequency, then swaps between them are attempted. A larger value improves
performance, but may reduce the efficiency of the exchange.

On the CUDA platform, the dynamics can slow down for a while after a context is
given a very different configuration, as happens when replicas are swapped or
when a context is re-used for another replica. OpenMM keeps the atom order that
it built for the previous configuration until its next scheduled reorder, which
makes the nonbonded calculation less efficient. This has been
[fixed](https://github.com/openmm/openmm/issues/5517) in OpenMM and will be
available from the 8.7 release.

<a id="truncated-mbar-analysis"></a>

### ✂️ Truncated MBAR analysis

When running HREX with a large number of replicas, computing the energy of each
replica at every λ value can become expensive. As a shortcut, energies can be
computed for a neighbourhood of windows only, with a large null energy used for
the rest. The size of the neighbourhood is set with `--num-energy-neighbours`,
e.g. a value of 2 computes energies for the current window and the two windows
on either side of it, and the null energy with `--null-energy`. The number of
neighbours is a trade-off between accuracy and computational cost, and around
20% of the number of replicas has been found to be a good starting point.

<a id="adaptive-replica-exchange"></a>

### 🎯 Adaptive replica exchange

For difficult perturbations, most of the uncertainty in the free energy often
comes from a few λ windows, while the rest converge quickly and then contribute
little as the simulation is extended. Adaptive replica exchange, enabled with
`--adaptive-repex`, concentrates the sampling on the slow windows. After a
burn-in period of standard replica exchange, set with `--adaptive-burn-in`, the
windows are ranked at each checkpoint, or every `--adaptive-rank-frequency` if
set. Only the highest ranked ("hot") windows are propagated and exchanged every
cycle, with every window joining in every `--adaptive-mix-interval` cycles, as
well as on checkpoint cycles. A window that misses a frame cycle saves its frame
the next time it is propagated.

Each pair of neighbouring windows is ranked by σ√g of the reduced energy
differences between them, where σ is the standard deviation and g the
statistical inefficiency, which sets the uncertainty of its free energy
difference. Pairs are made hot in order of rank for as long as doing so reduces
the variance of the final free energy for the compute of the whole run,
accounting for the samples each window has already collected and for cold
windows costing and sampling `--adaptive-mix-interval` times less than hot ones.
The following are always hot:

- pairs whose estimate drifts during the simulation or, for pairs with narrow
  energy distributions, whose forward and reverse free energy estimates
  disagree,
- pairs that rarely exchange,
- windows with fewer than `--adaptive-min-samples` statistically independent
  samples since the burn-in,
- for ring-breaking perturbations that break or make a single bond, windows in
  which the bond distance has fewer than `--adaptive-min-samples` statistically
  independent samples, since a slow distance can bias the free energy without
  showing in the energy differences.

The windows either side of each hot window are also made hot, so that exchange
carries configurations into and out of them, and a window only stops being hot
after it has been found cold at two consecutive rankings, so no window is cold
until the second ranking after the burn-in.

The replicas propagated in each cycle are split into batches with no more
replicas on any GPU than it can propagate at once: `--oversubscription-factor`,
or fewer if the GPU has fewer contexts. With a context per replica, the hot
windows are topped up with the cold windows that contribute the most
uncertainty until every GPU fills as many batches as the busiest GPU needs,
since those windows take no extra time. When contexts are re-used, replicas
are assigned to them in a strided rather than contiguous pattern, so that the
hot windows are spread evenly over the GPUs, and the hot windows aren't topped
up, since a window added to a busy context would need another pass.

The `--runtime` is the simulation time of the hot windows, so the remaining
windows are sampled for less time and the windows have different numbers of
energy samples. For the same `--runtime`, adaptive replica exchange gives
roughly the same uncertainty as standard replica exchange for less compute.
To reduce the uncertainty instead, increase the `--runtime` until the run takes
as long as standard replica exchange would, so that the slow windows are
sampled for longer. It doesn't help a window that is stuck to escape.

Every window is propagated on checkpoint cycles, so the `--checkpoint-frequency`
should be several times the `--adaptive-mix-interval` multiplied by the
`--energy-frequency`, which can't be changed on restart. Ranking is cheap and
writes no files, so if checkpoints are far apart, e.g. every 500 ps, setting
`--adaptive-rank-frequency` to around 100 ps lets windows go cold sooner after
the burn-in and respond sooner as the run goes on. The hot windows are saved at
each checkpoint, so a restart carries on with those of the last checkpoint. The
default burn-in of 500 ps also allows for equilibration, which is off by
default. If the system has been equilibrated with `--equilibration-time`, a
burn-in of around 200 ps is enough. Raising the burn-in on restart beyond the
current time makes every window hot again until it is reached. The saving is
largest when few windows are slow. If most of the windows are hot, adaptive
replica exchange costs almost as much as standard replica exchange.

A larger `--adaptive-mix-interval` saves more compute on the cold windows, but
samples them less and exchanges configurations between hot and cold windows less
often, which slows their movement across the λ range. The ranking accounts for
the reduced sampling, so fewer windows go cold as the interval grows, but not
for the slower exchange, so the interval isn't tuned automatically. Each ranking
logs the estimated compute per cycle and final variance relative to every window
being hot. If most windows stay hot, a smaller interval costs little, while if
most go cold, a larger interval saves more. Values between 2 and 8 are
reasonable, and the interval can be changed on restart.

<a id="multi-conformational-seeding"></a>

## 🌱 Multi-conformational seeding

By default, every λ window starts from the coordinates of the input system,
i.e. the reference end state (λ = 0). When the two end states prefer different
conformations, e.g. a different ligand pose, side chain rotamer or water
network, the windows near λ = 1 then start far from their own equilibrium.
They need longer to relax, and replica exchange can carry the λ = 0
conformation across the whole λ range.

For [replica exchange](#replica-exchange) simulations, the windows closest to
the perturbed end state can instead start from an equilibrated λ = 1 system,
passed with `--perturbed-system`:

```
somd2 reference.s3 --perturbed-system perturbed.s3 --replica-exchange
```

The windows with λ > 0.5 start from the perturbed system, and the rest from the
input system, or the other way round with `--swap-end-states`. Replica exchange
then mixes the two sets of conformations, so both are sampled throughout. The
option has no effect without `--replica-exchange`.

The perturbed system must be the same system as the input, with the same atoms
in the same order. SOMD2 takes its λ = 1 coordinates, i.e. the `coordinates1`
property of each perturbable molecule and the coordinates of everything else,
and its periodic box. With [GCMC](#gcmc), which runs at constant volume, the box
must match that of the input system.

The perturbed system can be made by equilibrating the input system at λ = 1 with
Sire. Dynamics on a system linked to its perturbed end state update the
`coordinates1` property of the perturbable molecules:

```python
import sire as sr

mols = sr.load("reference.s3")

# Equilibrate at lambda = 1, starting from the lambda = 1 coordinates.
mols = sr.morph.link_to_perturbed(mols)
mols = mols.minimisation(lambda_value=1.0).run().commit()

# Relax the solvent with the heavy atoms of everything else restrained.
restraints = sr.restraints.positional(
    mols, atoms=mols["not water and not element H"], k="10 kcal mol-1 A-2"
)
d = mols.dynamics(
    lambda_value=1.0, timestep="1fs", temperature="25oC", restraints=restraints
)
d.run("100ps")
mols = d.commit()

# Then equilibrate without restraints.
d = mols.dynamics(lambda_value=1.0, timestep="2fs", temperature="25oC")
d.run("2ns")
mols = d.commit()

sr.stream.save(mols, "perturbed.s3")
```

How long to equilibrate depends on the system: a protein-ligand complex
generally needs longer than a ligand in solvent, and more if the λ = 1
conformation differs a lot from the input. Running the dynamics without a
pressure keeps the box of the input system, as needed for GCMC. If the λ = 1
system is equilibrated at constant pressure, its box will differ, so for GCMC
it should be rescaled to the input system's box and re-equilibrated at
constant volume. The input system should be equilibrated at λ = 0 in the same
way, so that both end states start from comparable conditions.

<a id="rest2"></a>

## 🌡️ REST2

SOMD2 also supports replica exchange with solute scaling
([REST2](https://pubs.acs.org/doi/10.1021/jp204407d)), to improve sampling for
perturbations involving conformational changes, e.g. ring flips. It is enabled
with the `--rest2-scale` option, which specifies the "temperature" of the REST2
region relative to the rest of the system.

By default, the REST2 region comprises the perturbed atoms, i.e. atoms whose
element changes between the end states, including ghost atoms, and heavy atoms
whose Lennard-Jones parameters change, along with any ring systems that contain
them or are bonded to them, and the atoms within `--rest2-bonds` bonds of these
(2 by default). Torsions are only scaled when all four atoms are in the REST2
region, so this includes the torsions about every bond to a perturbed atom, and
about the bonds joining a perturbed ring to the rest of the molecule, e.g. for
a ring that flips, while keeping the region, and the change in energy between λ
windows, small. The resolved selection is logged and written to the
config file.

A different region can be chosen with `--rest2-selection`, a `Sire` selection
string. Use `--rest2-selection none` to scale *all* atoms in perturbable
molecules. Atoms in other, non-perturbable molecules can be added with a
selection. If the selection includes atoms in perturbable molecules, only the
selected atoms of those molecules are scaled, so a subset of a perturbable
molecule can be chosen.

The REST2 schedule starts and ends at 1.0, peaking at the value of
`--rest2-scale` in the middle of the λ schedule. By default each step
multiplies the scale factor by the same ratio, giving a geometric ladder of
effective temperatures, which helps sampling propagate between windows when a
large scale factor is used. Use `--rest2-profile linear` for a linear rise
instead. Passing multiple values to `--rest2-scale` gives full control of the
schedule, in which case there must be one value for each λ window.

<a id="gcmc"></a>

## 💧 GCMC

SOMD2 also supports grand canonical Monte Carlo (GCMC) water sampling using
the [loch](https://github.com/OpenBioSim/loch) package. This can be enabled
using the `--gcmc` option. By default, GCMC moves are attempted within a sphere
centred on the perturbed atoms, i.e. atoms whose element changes between the
end states, including ghost atoms, and heavy atoms whose Lennard-Jones
parameters change, or the whole ligand for ABFE. The
radius covers these atoms in both end states, plus `--gcmc-radius-padding`
(5 Å by default), and enough ghost waters are added to fill the free volume of
the sphere, i.e. its volume less the waters and heavy atoms already inside,
other than atoms that vanish in either end state, plus a margin for
fluctuations. More are added to cover fluctuations in the number of waters in
the box from bulk moves, which are controlled by
`--gcmc-bulk-sampling-probability`. The resolved selection, radius and number of
waters are logged and written to the config file.

To define a different GCMC region, use the `--gcmc-selection` option, which
should be a `Sire` selection string that specifies the atoms defining the centre
of geometry for the GCMC region. The radius of the GCMC sphere can be set with
the `--gcmc-radius` option, and the number of ghost waters with
`--gcmc-num-waters`. To attempt moves within the entire simulation box, use
`--gcmc-selection none`. To see all GCMC related options, run:

```
somd2 --help | grep -A2 '  --gcmc'
```

Each GCMC move evaluates its trials in parallel batches, set with
`--gcmc-batch-size`, up to a total of `--gcmc-num-attempts`. Only the first
accepted trial of a batch is used, so if more than one trial is accepted per
move on average, the rest of each batch is wasted, and the batch size should be
reduced. The [viewer](#viewer) shows the number accepted per move for each λ
window. These options can be changed on restart.

> [!IMPORTANT]
> GCMC is only supported when using the CUDA or OpenCL platforms.

When using the CUDA platform, make sure that `nvcc` is in your `PATH`. If you
require a different `nvcc` to that provided by conda, you can set the
`PYCUDA_NVCC` environment variable to point to the desired `nvcc` binary.
Depending on your setup, you may also need to install the `cuda-nvvm` package
from `conda-forge`. If compiling fails with `unsupported GNU version`, see the
[loch notes](https://github.com/OpenBioSim/loch#notes) for choosing the
compiler that `nvcc` uses.

<a id="terminal-ring-flip-monte-carlo"></a>

## 🔄 Terminal ring flip Monte Carlo

SOMD2 supports terminal ring flip Monte Carlo (MC) moves to improve sampling
of terminal aromatic rings in perturbable ligands, as described in
[this paper](https://doi.org/10.26434/chemrxiv-2025-2zkx5).
Each move attempts a discrete rotation of a terminal ring around the bond
connecting it to the rest of the molecule, accepted or rejected via the
Metropolis criterion. Terminal ring groups are detected automatically from
the molecular connectivity of perturbable molecules.

To enable terminal flip MC, set the frequency at which moves are attempted:

```
somd2 perturbable_system.bss --terminal-flip-frequency "1 ps"
```

The flip angle for each group is determined automatically from the ring
geometry. To override this for all groups:

```
somd2 perturbable_system.bss --terminal-flip-frequency "1 ps" --terminal-flip-angle "180 degrees"
```

<a id="ghost-atom-modifications"></a>

## 👻 Ghost atom modifications

SOMD2 modifies the bonded terms of ghost atoms to avoid spurious coupling to the
physical system, using the approach described in
[this paper](https://pubs.acs.org/doi/10.1021/acs.jctc.0c01328). The
modifications are made with the [ghostly](https://github.com/OpenBioSim/ghostly)
package, and are enabled by default, but can be disabled with
`--no-ghost-modifications`.

The default ghostly options can be changed by passing `key=value` pairs to
`--ghostly-kwargs`:

```
somd2 perturbable_system.bss --ghostly-kwargs k_soft=3 stiffen_rotamers=true
```

From Python, or in a YAML config file, pass a dictionary instead, e.g.
`Config(ghostly_kwargs={"k_soft": 3, "stiffen_rotamers": True})`. Run
`ghostly --help` to see the available options.

Systems that have already been modified with ghostly, e.g. by running `ghostly`
on the input, raise an error unless `--no-ghost-modifications` is set, which
uses the existing modifications. To apply new modifications on top of the
existing ones, pass `--ghostly-kwargs force=true`.

<a id="lambda-schedules"></a>

## 📈 Lambda schedules

How the perturbation is applied along the λ coordinate is controlled by the
`--lambda-schedule` option. The default, `standard_morph`, is intended for
relative binding free energy (RBFE) simulations. The available schedules are:

| Schedule | Description |
| --- | --- |
| `standard_morph` | Linear interpolation between the two end states. |
| `charge_scaled_morph` | As above, but with charges scaled at intermediate λ values. |
| `annihilate` | Absolute binding or hydration free energies, removing all non-bonded interactions. |
| `decouple` | Absolute binding or hydration free energies, removing only intermolecular interactions. |
| `ring_break_morph` | Ring-breaking perturbations. |
| `reverse_ring_break_morph` | Ring-making perturbations, i.e. the reverse of the above. |

For the `annihilate`, `decouple`, and ring-breaking schedules, appropriate
restraints can be generated automatically. See the sections below.

When an angle becomes linear at one end state, e.g. a C=C bond that becomes a
C≡C bond, the forces from torsions and impropers through it diverge as its
atoms become collinear, which can crash simulations at intermediate λ. By
default (`--torsion-window auto`), SOMD2 detects angles that are linear at
only one end state and have a non-zero torsion or improper through them at the
other end state. The torsions and impropers of each affected molecule then
change over only part of each stage of the schedule: the first half when its
angles are linear at λ = 1, the second half when they are linear at λ = 0, or
the middle half when both occur. Other molecules are unaffected, and the angles
are logged. Use `--torsion-window true` to apply this whenever an angle becomes
linear, or `false` to disable it. Simulations started before this option
existed must be restarted with `--torsion-window false`.

<a id="absolute-binding-free-energies"></a>

## 🧬 Absolute binding free energies

Absolute binding free energy (ABFE) calculations are supported using the
`annihilate` and `decouple` λ schedules. Both first discharge the ligand, then
remove its Lennard-Jones interactions: `annihilate` removes all non-bonded
interactions, including those within the ligand, whereas `decouple` retains the
intramolecular terms.

Unlike RBFE, no atom mapping is needed to set up an ABFE calculation, so the
perturbable system can be created directly with
[Sire](https://github.com/OpenBioSim/sire). Load the system for each leg, i.e.
the ligand in the protein-ligand complex (bound) and in solvent (free), then
decouple the ligand and update the system with the result:

```python
import sire as sr

mols = sr.load("system.prm7", "system.rst7")

mol = sr.morph.decouple(mols["resname LIG"], as_new_molecule=False)
mols.update(mol)

sr.stream.save(mols, "bound.s3")
```

Here `resname LIG` is a `Sire` selection string for the ligand; adjust it to
match your system. The ligand is now a perturbable molecule, and the system can
be run with either schedule:

```
somd2 bound.s3 --lambda-schedule decouple
```

> [!WARNING]
> Always create the perturbable ligand with `sr.morph.decouple()`, even when
> using the `annihilate` schedule. The λ schedule alone chooses between
> decoupling and annihilation. `sr.morph.annihilate()` also removes the ligand's
> bonded terms, so the ligand falls apart as λ increases unless every atom is
> restrained.

The ligand must be restrained within the binding site. If no Boresch restraint
is passed, one is generated automatically for the bound leg, i.e. when the
system contains a protein as well as the ligand and water, and is added to any
other restraints that are passed. A Boresch restraint is therefore always used
for the bound leg, since the standard state correction depends on it. It is
generated by minimising the system, running a short trajectory at λ = 0, then
choosing the anchor atoms and force constants from it. The length of this
trajectory and the frequency at which frames are saved can be controlled with
the `--restraint-search-time` and `--restraint-search-frequency` options. By
default the receptor anchor atoms are chosen from the protein backbone; use
`--restraint-search-receptor-selection` to pass a `Sire` selection string
instead.

The restraint is written to `abfe_restraint.s3` in the output directory and is
reloaded on restart, since the accumulated free energy corresponds to that
particular restraint. The standard state correction is logged and written to
the metadata of the energy trajectory, so analysis code can apply it without
needing to scan the log.

> [!NOTE]
> The Beutler soft-core form, enabled with `--softcore-form beutler`, is only
> supported with the ABFE schedules, or a custom schedule.

<a id="ring-breaking-perturbations"></a>

## 🧬 Ring-breaking perturbations

Perturbations that break (or form) a ring are supported using the
`ring_break_morph` schedule, or `reverse_ring_break_morph` for the ring-making
direction.

```
somd2 perturbable_system.bss --lambda-schedule ring_break_morph
```

These perturbations require a pair of Morse restraints on the atoms of the bond
that is broken. If no Morse restraints are passed, both are generated
automatically and added to any other restraints that are passed. A "hard" Morse
potential replaces the harmonic bond, inheriting its force constant and
equilibrium length, and is switched off as a weaker "soft" Morse restraint holds
the fragment in place. Their well depths and the force constant of the soft
restraint can be controlled with the `--morse-hard-well-depth`,
`--morse-soft-well-depth`, and `--morse-soft-force-constant` options.

Unlike the ABFE restraints, these are regenerated on each run rather than being
cached, since they are derived from the bond parameters alone and are therefore
identical every time.

> [!TIP]
> The defaults are a reasonable starting point, but ring-breaking perturbations
> are demanding. A non-uniform spacing of λ values, set with `--lambda-values`,
> is typically needed to obtain good overlap around the point at which the bond
> is broken. The [alchemate](https://github.com/akalpokas/alchemate) package
> provides workflows for iteratively optimising the λ schedule.

<a id="charge-change-perturbations"></a>

## 🧬 Charge-change perturbations

Perturbations that change the net charge of the system are handled
automatically using the co-alchemical ion method. The charge difference between
the two end states is computed when the system is loaded, and, if it is
non-zero, a number of water molecules equal to the absolute charge difference
are perturbed into counter-ions alongside the main perturbation, keeping the
total charge constant at every λ value. The waters furthest from the
perturbable molecule are chosen, and the ion type is picked to offset the charge
change, re-using the parameters of a free ion already present in the system
where possible.

No options are needed to enable this. The automatically detected value can be
overridden with `--charge-difference`, which takes the perturbed charge minus
the reference charge:

```
somd2 perturbable_system.bss --charge-difference -1
```

The molecules chosen as alchemical ions are written to `alchemical_ions.npz` in
the output directory and reused on restart, so that ion selection does not
depend on anything that might have changed between runs.

Since a co-alchemical ion is only meaningful in the bulk, SOMD2 can restrain it
away from the perturbable region. Passing a distance to
`--coalchemical-restraint-dist` adds an inverse-distance restraint between each
ion and the atom closest to the centre of geometry of the perturbable molecule,
preventing the ion from drifting into the binding site and interacting with the
protein or ligand:

```
somd2 perturbable_system.bss --coalchemical-restraint-dist "10 A"
```

> [!NOTE]
> These restraints are *added* to any others in use. Restraints passed via the
> Python API, and those generated automatically for the ABFE and ring-breaking
> schedules described above, are all retained.

<a id="debugging-with-energy-components"></a>

## 🐞 Debugging with energy components

To help diagnose simulation instabilities, SOMD2 can record the potential
energy contribution from each OpenMM force group. This is enabled with the
`--save-energy-components` flag:

```
somd2 perturbable_system.bss --save-energy-components
```

One Parquet file per λ window is written to the output directory, named
`energy_components_<lambda>.parquet`. Times are in nanoseconds and energies in
kcal/mol; both are stored as schema metadata in the file.

The recording interval depends on the runner and active samplers:

- **Replica exchange**: always `energy-frequency`
- **Standard runner, no MC**: `energy-frequency`
- **Standard runner, with MC**: the shortest active MC frequency, i.e.
  `gcmc-frequency`, `terminal-flip-frequency`, or the smaller of the two
  when both are active

> [!NOTE]
> Energy components are written more frequently than checkpoint files and are
> not guarded by the file lock, so they may lead the checkpoint files by up
> to one `checkpoint-frequency` interval when copying output mid-simulation.

<a id="copying-output-files-during-a-simulation"></a>

## 📋 Copying output files during a simulation

When SOMD2 writes checkpoint files it acquires an exclusive
[file lock](https://py-filelock.readthedocs.io) on `somd2.lock` inside the output
directory. This guarantees that checkpoint files are always in a consistent
state on disk.

If you want to copy the output directory while a simulation is running (for
example, to create a backup or to inspect intermediate results), acquire the
same lock first so that you do not copy files mid-write. On Linux/macOS this
can be done with the `flock` command:

```bash
flock /path/to/output/somd2.lock cp -r /path/to/output /destination
```

Or from Python using the [filelock](https://pypi.org/project/filelock/) package
(which `somd2` already depends on):

```python
from filelock import FileLock

with FileLock("/path/to/output/somd2.lock"):
    # copy files here
    ...
```

> [!CAUTION]
> The `--timeout` option (default: `300 s`) controls how long SOMD2 will
> wait to re-acquire the lock after your copy completes. If you hold the lock
> for longer than this, the simulation will raise a `Timeout` error.

<a id="analysis"></a>

## 🧮 Analysis

Simulation output is written to the directory given by `--output-directory`.
This contains a number of files, including
[Parquet files](https://en.wikipedia.org/wiki/Apache_Parquet) for the energy
trajectories of each λ window. These can be analysed with
[BioSimSpace](https://github.com/OpenBioSim/biosimspace), e.g. for an output
directory called `output1`:

```python
import BioSimSpace as BSS

pmf1, overlap1 = BSS.FreeEnergy.Relative.analyse("output1")
```

The free-energy difference between two legs, e.g. the bound and free legs of a
perturbation, can then be computed from their PMFs:

```python
pmf2, overlap2 = BSS.FreeEnergy.Relative.analyse("output2")

free_nrg = BSS.FreeEnergy.Relative.difference(pmf1, pmf2)
```

The [viewer](#viewer) and [`somd2-summary`](#summary-from-the-command-line) also
run this analysis, and pair the legs of each perturbation automatically.

<a id="viewer"></a>

## 📊 Viewer

SOMD2 includes a web viewer for monitoring and analysing simulations, either
while they are running or once they are complete. To view one or more output
directories, run:

```
somd2-view output1 output2
```

Then open `http://127.0.0.1:8000` in a browser. A path can also be a directory
containing several output directories, e.g. the bound and free legs of a
perturbation, in which case all of them will be listed. Use `--port` to choose
a different port and `--open` to open a browser automatically.

New output directories are picked up while the viewer is running, so a whole
campaign can be monitored by pointing the viewer at a single parent directory,
even an empty one, before any jobs have started. Each simulation appears once it
starts writing output.

The viewer shows:

- Progress, simulation speed, and an estimate of the time remaining, along with
  any recent warnings or errors from the log file.
- Depictions of the perturbed molecules at each end state, in the style of
  BioSimSpace's `viewMapping`, highlighting the atoms that are unique to each end
  state, i.e. ghosts at the other, or that change element.
- An interactive 3D view of the same molecules, using a conformer generated with
  RDKit. The end states are aligned on their mapped atoms, so switching between
  them shows what changes. Stereochemistry is taken from the first saved
  coordinates, and flagged as unknown until there are some. This uses
  [3Dmol.js](https://3dmol.org), which is included with the viewer under its
  BSD-3-Clause licence.
- For a bound leg, the binding site from the latest saved coordinates of the
  λ = 0 window, with the protein as a cartoon and the residues around the
  perturbed molecule in detail. It is updated as the simulation runs.
- For a protein or peptide mutation, in place of the above, the protein at each
  end state from the latest saved coordinates of its window, with the mutated
  residues and any ligand in detail. Peptides with fewer than five amino acids
  are depicted like any other perturbed molecule.
- In either of the above, the waters within 6 Å of the perturbed molecule or
  mutated residues, which can be turned off. For GCMC simulations, the waters
  in the GCMC region are also shown, along with the region itself, leaving out
  ghost waters.
- The MBAR free energy, PMF, overlap matrix, and forward and backward
  convergence. These are updated in the background as new data is written. For
  ABFE simulations, the standard state correction for the Boresch restraint is
  also shown.
- Replica exchange statistics, i.e. the transition matrix, neighbour swap
  acceptance, replica state trajectories, and round trips.
- Energy components as a function of time for each λ window. These are
  written at each checkpoint, or at every energy sample when using
  `--save-energy-components`.
- GCMC and terminal flip Monte Carlo statistics, if active, including the
  number of waters in the GCMC region over time.
- Any restraints, e.g. a Boresch restraint for an ABFE simulation, or Morse
  restraints for a ring-breaking perturbation.
- The λ schedule, REST2 scale factors, configuration options, and tuned PME
  parameters.

The page refreshes automatically, with the interval set in the header.
Sections can be collapsed by clicking their heading.

Use the "Save as PDF" button to create a report of a simulation, e.g. to attach
to a GitHub issue alongside the input needed to reproduce a problem. Collapsed
sections are left out of the PDF, so sensitive content, such as the structures
of proprietary molecules, can be hidden before saving. Each chart can also be
saved on its own as SVG or PNG, and the 3D views as PNG, e.g. to use in another
document. For a higher quality image, "Save for Blender" saves a script that
sets up the binding site or mutation in [Blender](https://www.blender.org), as
shown and from the same view, for rendering with the
[Molecular Nodes](https://github.com/BradyAJohnston/MolecularNodes) extension.
Run it from Blender's Scripting tab, then render with F12.

When the viewer finds related simulations, a summary page is added to the top
of the list of runs. Repeats of the same simulation are grouped, using the
end-state topologies and the options that can't change on restart, and their
free energies averaged, with a standard error. Potential problems are
highlighted for each simulation, e.g. stopped runs, poor overlap or replica
mixing, or repeats that disagree, so problematic edges can be spotted early in a
campaign. Results are updated in the background while the summary page is open.

The bound and free legs of the same perturbation are paired to give the
relative binding free energy, or the absolute binding free energy when the
bound leg's Boresch restraint was generated automatically. Absolute hydration
free energies are given for free legs run with the `decouple` schedule, or with
the `annihilate` schedule when paired with a vacuum leg. Free and vacuum legs of
the same relative perturbation are paired to give the relative hydration free
energy.

Repeats are also listed together in the list of runs. Opening one shows the
free energy profiles of all of the repeats on one plot, along with their mean,
and a table comparing them, above the results for the selected repeat. The
systems identified for each run are cached in `$XDG_CACHE_HOME/somd2/viewer`,
or `~/.cache/somd2/viewer`, so that repeats are grouped straight away next
time. Run `somd2-view --clear-cache` to clear it, or add it when starting the
viewer to clear it first.

For a relative binding free energy campaign, a network page can also be shown,
using a file that lists the edges of the perturbation network, one per line as
`ligand_a ligand_b`, with any further columns ignored. This is the format of the
`network.dat` file written by BioSimSpace and
[ligand_fep_workflows](https://github.com/OpenBioSim/ligand_fep_workflows). A
`network.dat` directly in one of the paths given to `somd2-view` is used
automatically, or a file can be passed with `--network`. The runs for an edge
are expected somewhere below a directory named after the two ligands, e.g.
`ligand_a~ligand_b/bound_0` or `ligand_a~ligand_b/free/run_0`, with the order of
the names giving the direction run. The names can be separated by `~`, `-`,
`_`, `->` or `_to_`.

The network is drawn as an interactive graph, with each edge coloured by its
status and labelled with its free energy as results come in. Edges run in both
directions are checked for hysteresis, and cycles in the network for closure,
to help find problem edges. A free energy for each ligand is fitted to the
results for all of the edges, relative to the mean or to a reference ligand
with a known value, which you can choose on the page. Clicking a ligand shows
its structure and the results for its edges.

To launch the viewer alongside a simulation, pass the `--view` option to
`somd2`:

```
somd2 perturbable_system.bss --view
```

The viewer runs in a separate process. Its address is written to the log, and
it is opened in a browser automatically when a display is available. Once the
simulation ends, the viewer keeps running while a page is open, so the final
results can still be viewed, then stops shortly after the last page is closed.
On a cluster, the viewer stops when the job ends.

The viewer uses port 8000 by default, which can be changed with `--view-port`,
or for both `--view` and `somd2-view` by setting the `SOMD2_VIEW_PORT`
environment variable, e.g. on a remote machine whose viewers are reached through
a forwarded port. The option takes precedence over the variable. If the port is
in use by the viewer of a simulation that has ended, that viewer is replaced.
Otherwise, e.g. if another simulation on the same machine is still running, the
next free port is used. To monitor several simulations on one page, run
`somd2-view` on their parent directory instead.

Any errors in the viewer are logged to `viewer.log` in the output directory
when using `--view`, or to the terminal for `somd2-view`, unless a file is
given with `--log-file`. Please include the log when reporting a problem with
the viewer.

> [!NOTE]
> Free energies are only estimated when the output directory holds data for
> every λ value, so directories from simulations that only sampled a subset of
> windows will show progress but no free energy.

> [!TIP]
> The viewer only listens on `127.0.0.1` by default. To view a simulation
> running on a remote machine, forward the viewer's port over SSH, e.g.
> `ssh -N -L 8000:localhost:8000 user@remote`, then open
> `http://127.0.0.1:8000` locally. Use the port from the address written to
> the log, since it may not be 8000 if that port was in use. Over SSH, `--view`
> doesn't open a browser automatically. On a cluster, the simulation usually
> runs on a compute node that can't be reached this way, so instead run
> `somd2-view` on the login node, pointing at the output directory, and forward
> its port.

<a id="summary-from-the-command-line"></a>

### 📋 Summary from the command line

The same summary can be printed without starting the viewer, e.g. on a cluster
or from a script:

```
somd2-summary output_directories
```

Every run is analysed first, which can take a while for a large campaign, so
pass `--no-analysis` for a quick check of progress alone. All free energies are
in kcal/mol, and problems are shown in colour when printing to a terminal,
unless `NO_COLOR` is set. Each table can also be written as a CSV file with
`--csv directory`, and the whole summary as JSON with `--json file`, or to
standard output in place of the tables with `--json -`. The JSON has a `version`
field, which changes whenever its structure does.

<a id="note-for-somd1-users"></a>

## 📝 Note for SOMD1 users

SOMD2 can be run in SOMD1 *compatibility* mode by passing the
`--somd1-compatibility` option. This makes the perturbation consistent with
SOMD1, i.e. it uses the same modifications to the bonded terms involving dummy
atoms.

It is also possible to run SOMD2 using an existing SOMD1 perturbation file. To
do so, create a stream file for the λ = 0 state. For input generated by
`prepareFEP.py` with the prefix `somd1`, this can be done as follows:

```python
import BioSimSpace as BSS

# Load the lambda = 0 state from prepareFEP.py
system = BSS.IO.readMolecules(["somd1.prm7", "somd1.rst7"], reduce_box=True)

# Write a stream file.
BSS.Stream.save(system, "somd1")
```

This writes a stream file called `somd1.bss`, which can be run with:

```
somd2 somd1.bss --pert-file somd1.pert --somd1-compatibility
```

Only the required options are shown. The others take their default values, and
can be set as usual.

To use the SOMD2
[ghost atom bonded-term modifications](https://github.com/OpenBioSim/ghostly)
instead, omit the `--somd1-compatibility` option.

<a id="python-api"></a>

## 🐍 Python API

SOMD2 can also be used from Python, so that it can be embedded in other
scripts.

A few options take objects rather than values, so cannot be set directly on the
command line. A custom λ schedule can be passed to `lambda_schedule` as a
`sire.cas.LambdaSchedule`, rather than one of the named schedules, and
user-defined restraints can be passed to `restraints`.

Both options can also be set via a YAML configuration file, where they are
stored as a hex string of the serialised object. This is the form written to
`config.yaml`, so the simplest way to obtain one is to configure the option in
Python, run a simulation, and re-use the value from the resulting file.

Alternatively, both accept a path to a [Sire](https://github.com/OpenBioSim/sire)
stream file containing the serialised object, which can be written with
`sire.stream.save`:

```
somd2 perturbable_system.bss --lambda-schedule my_schedule.s3 --restraints my_restraints.s3
```

<a id="known-issues"></a>

## ⚠️ Known issues

If using the regular `Runner` class from Python, calls to its `run()` method
must be guarded by an `if __name__ == "__main__":` block, since it uses
multiprocessing with the `spawn` start method.

During a checkpoint cycle trajectory frames are stored in memory before being
paged to disk. When running replica exchange simulations with a large number
of replicas this can lead to exceeding the temporary file storage limit on
some systems, causing the simulation to hang. This can be resolved by either
reducing the frequency at which frames are stored, or checkpointing more
frequently. (Frames are written to disk and cleared from memory at each
checkpoint.)

PyMBAR uses JAX by default for GPU acceleration, which can cause issues in
some environments. If you encounter issues when analysing simulation output,
try setting the `PYMBAR_DISABLE_JAX` environment variable to `1`. The
[viewer](#viewer) does this automatically.
