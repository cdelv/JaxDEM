<p align="center">
  <a href="https://cdelv.github.io/JaxDEM"><img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/hero.webp" width="100%" alt="The word JaxDEM, built from 150,000 grains, falls and becomes a pile"></a>
  <br>
  <sub>The title is a simulation: 152,908 frictional grains, 13,500 time steps, 14 seconds, 221 million particle-steps per second.</sub>
</p>

<div class="github-only" align="center">
  <a href="https://pypi.org/project/JaxDEM/"><img src="https://img.shields.io/pypi/v/JaxDEM?style=flat-square" alt="PyPI version"></a>
  <a href="https://github.com/cdelv/JaxDEM/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue?style=flat-square" alt="Python 3.12 or newer"></a>
  <a href="https://cdelv.github.io/JaxDEM"><img src="https://img.shields.io/badge/docs-cdelv.github.io-blue?style=flat-square" alt="Documentation"></a>
  <a href="https://github.com/cdelv/JaxDEM/actions/workflows/docs.yml"><img src="https://img.shields.io/github/actions/workflow/status/cdelv/JaxDEM/docs.yml?branch=main&label=docs%20build&style=flat-square" alt="Documentation build status"></a>
  <a href="https://github.com/cdelv/JaxDEM/blob/main/LICENSE"><img src="https://img.shields.io/github/license/cdelv/JaxDEM?style=flat-square" alt="License"></a>
</div>

JaxDEM is a discrete element method (DEM) library written in [JAX](https://docs.jax.dev/en/latest/). DEM models a granular material, such as sand, powder, pills or rock, as a set of separate particles. Each particle obeys Newton's laws, and each contact between two particles gives a force. The behavior of the bulk comes from those contacts.

The same loop does molecular dynamics (MD). Replace the contact law with an MD force law like Lennard-Jones or WCA potential and add a thermostat, and the particles are atoms or colloids. The [temperature and density example](https://cdelv.github.io/JaxDEM/auto_examples/temperature_density_control.html) shows the thermostat, and the [force model guide](https://cdelv.github.io/JaxDEM/auto_examples/force_model_guide.html) compares the two force laws.

A particle in JaxDEM is one of four kinds, in 2D or 3D:

- A **sphere** is the basic particle. In 2D it is a disk.
- A **clump** is a rigid body made of particles that cannot move against each other. The clump moves and turns as one body.
- A **deformable particle** is a body that changes its shape. Its surface is a mesh of nodes. Springs between the nodes resist stretch, hinges resist bending, and it could conserve its volume. A cloth, a sheet of paper, a cell and a soft capsule are deformable particles.
- A **mesh** is a surface made of flat triangles, or of line segments in 2D. Use it for a wall or a body with flat faces and sharp edges, such as the glass of an hourglass. A sphere touches the face, the edge or the corner of a triangle. A closed mesh is also a rigid body: a polyhedron, or with a larger thickness a polyhedron with round edges (a spheropolyhedron).

JaxDEM runs on every backend that JAX supports: CPU, GPU and TPU. We tune and measure JaxDEM on NVIDIA GPUs with CUDA. JaxDEM also runs on a TPU, but we did not optimize it for that hardware, so do not expect the same performance there. AMD and Metal backeds were not tested rigurosly either. 

## Gallery

Each animation is a JaxDEM simulation. The line below each one gives the size of the run and its run time and thruput (N*steps/time [s]). The Timings section at the end has the details of the machine. The script for each animation is in [`demos`](https://github.com/cdelv/JaxDEM/tree/main/demos).

<table class="readme-gallery">
<tr>
<td colspan="6">
<img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/landslide.webp" width="100%" alt="A block of 1.2 million grains slides down a slope and flows around pillars">
<br>
<b>Landslide.</b> A block of 1,157,760 frictional grains goes down a 16° slope and flows around 14 pillars. The stripes show how the layers mix. 
<br>
<sub>1,157,760 grains · 79,842 fixed spheres · 33,300 time steps
<br>
<b>3&nbsp;min&nbsp;36&nbsp;s</b> · 194 million particle-steps/s</sub>
</td>
</tr>
<tr>
<td colspan="3" width="50%" valign="top">
<img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/rover.webp" width="100%" alt="A six-wheel rover drives over ripples and rocks of loose grains and leaves two ruts">
<br>
<b>Rover.</b> A six-wheel rover with the mass and the wheel size of Curiosity drives over ripples and rocks in the gravity of Mars. The ground is one million loose grains. Motors turn the wheels, and the friction between the wheels and the grains moves it forward. The rover is nine clumps that springs hold together: a chassis, two bogies and six wheels.
<a href="https://cdelv.github.io/JaxDEM/auto_examples/clump_guide.html">Clump guide</a>
<br>
<sub>1,008,272 grains · 82,053 rover, rock and floor spheres · 92,000 time steps
<br>
<b>9&nbsp;min&nbsp;41&nbsp;s</b> · 186 million particle-steps/s</sub>
</td>
<td colspan="3" width="50%" valign="top">
<img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/gripper.webp" width="100%" alt="Animation in five steps: a bag of grains comes down on a white marble on a tee, a pump jams the grains, the bag lifts the marble, carries it to a second tee, and lets go. The bag is drawn cut open, so the striped layers show how the grains flow and then lock">
<br>
<b>Jamming gripper.</b> A latex bag of coffee grains below a steel cup moves a glass marble from one tee to the next (<a href="https://doi.org/10.1073/pnas.1003250107">Brown et al., 2010</a>). The cup presses the loose bag on the marble. A pump takes the air out, the grains jam, and the bag becomes a solid that squeezes the marble. Friction carries the marble: the simulation has no air, so there is no suction and no bond. The pump is a pressure of 20 kPa on the membrane. The bag is one deformable particle, and the marble is one clump.
<a href="https://cdelv.github.io/JaxDEM/auto_examples/deformable_particle_guide.html">Deformable particle guide</a>
<br>
<sub>67,022 grains · 12,962 membrane nodes · 36,859 table, cup and marble spheres · 928,000 time steps
<br>
<b>14&nbsp;min&nbsp;31&nbsp;s</b> · 125 million particle-steps/s</sub>
</td>
</tr>
<tr>
<td colspan="3" width="50%" valign="top">
<img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/cloth.webp" width="100%" alt="A gingham silk cloth falls on a ball and hangs from it in folds">
<br>
<b>Cloth.</b> A sheet of silk, 1.2 m wide, falls on a ball and hangs in folds. The sheet is one deformable particle: a mesh of 75,776 nodes. Springs along the edges resist stretch, and hinges between the triangles resist bending. The weight, the bending rigidity and the shear rigidity of a light silk set the stiffness of the mesh. The sheet also collides with itself, so one fold cannot go through another fold. The ball is one clump of 52,237 spheres.
<a href="https://cdelv.github.io/JaxDEM/auto_examples/deformable_particle_guide.html">Deformable particle guide</a>
<br>
<sub>75,776 cloth nodes · 52,237 ball spheres · 30,000 time steps
<br>
<b>39&nbsp;s</b> · 115 million particle-steps/s</sub>
</td>
<td colspan="3" width="50%" valign="top">
<img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/polyhedra.webp" width="100%" alt="One thousand polyhedra fall into a glass tray and pile up: sharp ones on the left, rounded ones on the right">
<br>
<b>Polyhedra.</b> One thousand rigid bodies fall into a tray: the five Platonic solids, with sharp edges on the left and round edges on the right. Each body is one triangle mesh with a thickness. The contact surface is the set of points at that distance from the mesh, so a small thickness gives a polyhedron and a large thickness gives a spheropolyhedron.
<a href="https://cdelv.github.io/JaxDEM/auto_examples/facets_guide.html">Facets guide</a>
<br>
<sub>1,000 bodies · 16,000 triangles · 66,000 time steps
<br>
<b>2&nbsp;min&nbsp;1&nbsp;s</b> · 30 million particle-steps/s</sub>
</td>
</tr>
<tr>
<td colspan="3" width="50%" valign="top">
<img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/hourglass.webp" width="100%" alt="Sand runs through an hourglass, and then the hourglass turns over">
<br>
<b>Hourglass.</b> Sand flows through a neck that is 10 grains wide. Water flows faster from a full vessel. Sand does not: the grains above the neck hold each other, so the flow rate stays constant. For this reason, an hourglass can measure time. The glass is a triangle mesh, and it turns over when the top bulb is empty.
<a href="https://cdelv.github.io/JaxDEM/auto_examples/facets_guide.html">Facets guide</a>
<br>
<sub>53,635 grains · 11,136 triangles · 118,040 time steps
<br>
<b>3&nbsp;min&nbsp;37&nbsp;s</b> · 48 million particle-steps/s</sub>
</td>
<td colspan="3" width="50%" valign="top">
<img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/slump.webp" width="100%" alt="Three tubes go up: the spheres spread flat, the jacks make a pile, the stars stay as a tower. Below, a close view of a sphere, a jack and a star">
<br>
<b>Grain shape.</b> Three tubes hold spheres, short jacks and long stars. Then the tubes go up. Each jack and each star is a clump: one rigid body made of 7 or 19 spheres. The bottom row shows one grain of each shape.
<a href="https://cdelv.github.io/JaxDEM/auto_examples/clump_guide.html">Clump guide</a>
<br>
<sub>49,100 grains of 98,900 spheres · 43,056 floor spheres · 96,000 time steps
<br>
<b>119&nbsp;s</b> · 139 million particle-steps/s</sub>
</td>
</tr>
<tr>
<td colspan="2" width="33%" valign="top">
<img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/crumple.webp" width="100%" alt="A sheet of graph paper is pulled into a ball, the ball keeps its creases, and the camera goes around it">
<br>
<b>Crumpled paper.</b> A force pulls each part of a sheet of office paper toward its center and then stops. The ball relaxes a little, but the creases stay. The sheet is the cloth model with the stiffness of paper and with plastic hinges: a hinge that stays bent keeps its bend.
<a href="https://cdelv.github.io/JaxDEM/auto_examples/rigid_elastic_viscoplastic_loading.html">Plasticity example</a>
<br>
<sub>75,776 nodes · 225,125 hinges · 159,980 time steps
<br>
<b>87&nbsp;s</b> · 146 million particle-steps/s</sub>
</td>
<td colspan="2" width="33%" valign="top">
<img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/shells.webp" width="100%" alt="One hundred soft shells in a box: a lid presses them against each other and holds them, and they lose their round shape to fill the gaps">
<br>
<b>Soft shells.</b> A lid presses 100 soft shells into the bottom of a box and holds them there. Each shell is one deformable particle: a closed mesh of 162 nodes with an energy for its volume, its area, its edge lengths and its bending. Under the lid, the shells lose their round shape and fill the gaps between them.
<a href="https://cdelv.github.io/JaxDEM/auto_examples/deformable_particle_guide.html">Deformable particle guide</a>
<br>
<sub>100 shells · 16,200 nodes · 676 lid spheres · 24,000 time steps
<br>
<b>60&nbsp;s</b> · 10 million particle-steps/s</sub>
</td>
<td colspan="2" width="33%" valign="top">
<img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/jamming.webp" width="100%" alt="A jammed packing of disks with its force network, moving along its softest vibrational mode">
<br>
<b>Jamming.</b> A box of 512 jammed disks. The lines are the contact forces. A few force chains carry most of the load. The motion is the softest vibration of the packing, calculated from the Hessian of its energy.
<a href="https://cdelv.github.io/JaxDEM/auto_examples/sphere_jamming_rattlers_dynamical_matrix.html">Jamming example</a>
<br>
<sub>512 disks · jamming search and vibrational modes · <b>21&nbsp;s</b></sub>
</td>
</tr>
<tr>
<td colspan="6">
<img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/emulsion.webp" width="100%" alt="Four boxes of oil and water beads with more soap from left to right: without soap the oil rises into one layer, with soap it stays in drops with a white coat">
<br>
<b>Oil, water and soap.</b> Four boxes start from the same mix of oil beads (yellow) and water beads (not drawn, blue). Without soap, the oil joins into one layer. A soap molecule is a head (white) bonded to an oil bead. Oil, water and heads are three species, and each pair of species has its own repulsion. The model is dissipative particle dynamics with the parameters of <a href="https://doi.org/10.1021/la0346346">Rekvig et al. (2003)</a>. Gravity is not to scale.
<a href="https://cdelv.github.io/JaxDEM/auto_examples/force_model_guide.html">Force model guide</a>
<br>
<sub>288,768 beads in four boxes · 57,801 time steps
<br>
<b>2&nbsp;min&nbsp;48&nbsp;s</b> · 119 million particle-steps/s</sub>
</td>
</tr>
<tr>
<td colspan="6">
<img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/flocks.webp" width="100%" alt="Four boxes of disks with more noise from left to right: without noise all the disks move in one direction, and with strong noise small groups move in all directions">
<br>
<b>Flocks.</b> Each disk moves at a constant speed and turns toward the average direction of its neighbors, with some noise (<a href="https://doi.org/10.1103/PhysRevLett.75.1226">Vicsek et al., 1995</a>). The disks also push each other away. The color is the direction of travel. Without noise, all the disks move in one direction. With more noise, the flock breaks into groups. The four flocks are one batch, and the rule is an integrator that the script defines.
<a href="https://cdelv.github.io/JaxDEM/auto_examples/vicsek_model.html">Vicsek example</a>
<br>
<sub>4 flocks of 4,096 disks · 101,080 time steps
<br>
<b>23&nbsp;s</b> · 157 million particle-steps/s</sub>
</td>
</tr>
<tr>
<td colspan="3" width="50%" valign="top">
<img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/cells.webp" width="100%" alt="A crowded sheet of soft cells that crawl, change their neighbors and press each other into polygons">
</td>
<td colspan="3" width="50%" valign="top">
<b>Crawling cells.</b> A sheet of 192 cells covers 95% of a box. Each cell is one deformable particle: a ring of 30 nodes with an energy for its area, its edge lengths and its bending. The rule of the flocks gives each cell a direction, and the color shows its direction of travel. The sheet is crowded, so the cells press each other into polygons and move in groups.
<a href="https://cdelv.github.io/JaxDEM/auto_examples/deformable_particle_guide.html">Deformable particle guide</a>
<br>
<sub>192 cells · 5,760 nodes · 43,600 time steps
<br>
<b>15&nbsp;s</b> after 11 s of compression · 37 million particle-steps/s</sub>
</td>
</tr>
<tr>
<td colspan="6">
<img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/glass.webp" width="100%" alt="Three boxes of disks with a higher packing fraction from left to right. The color shows how far each disk has moved: the disks of the first box all move away, and the disks of the last box stay in place for much longer">
<br>
<b>Near the glass transition.</b> A liquid of disks of two sizes at three packing fractions. A gray disk is still near its first position, and a red disk has moved by the diameter of a small disk or more. The time is logarithmic. The liquid at 0.79 is about 30 times slower than the liquid at 0.70, and its disks move in groups while their neighbors stay in place. The curves are the self-intermediate scattering functions of eight packing fractions: they go from 1 to 0 as the disks leave their first positions. Each liquid starts from the equilibrated liquid before it, at a lower packing fraction.
<br>
<sub>8 copies of 256 disks · 8 packing fractions · 22,563,200 time steps
<br>
<b>24&nbsp;min&nbsp;16&nbsp;s</b> · 32 million particle-steps/s</sub>
</td>
</tr>
</table>

## Features

Each row is one part of a simulation. A name in `code` is a key: give it to `System.create` as the type of that part, and the other parts of the script stay the same. The quick start below changes the contact law, the material and the collider in this way.

| Part | Options | Docs |
| :-- | :-- | :-- |
| Particles | Spheres and disks. Clumps: rigid bodies of particles. For spheres, JaxDEM calculates the mass and the inertia of their union. Deformable particles. Facets: segments and triangles, for walls, for moving meshes, and for rigid polyhedra. A facet has a thickness, so a mesh is also a spheropolyhedron. All in 2D and 3D. | [State](https://cdelv.github.io/JaxDEM/auto_examples/state_guide.html), [clumps](https://cdelv.github.io/JaxDEM/auto_examples/clump_guide.html), [deformable particles](https://cdelv.github.io/JaxDEM/auto_examples/deformable_particle_guide.html), [facets](https://cdelv.github.io/JaxDEM/auto_examples/facets_guide.html) |
| Pair forces | `spring`, `dampedspring`, `hertz`, `cundallstrack`, `lennard_jones`, `wca`, `wca_shifted`, etc. | [Force models](https://cdelv.github.io/JaxDEM/auto_examples/force_model_guide.html) |
| Force composition | `ForceRouter` gives each pair of species its own law. `LawCombiner` adds two or more laws into one. The two nest. | [Combining laws](https://cdelv.github.io/JaxDEM/auto_examples/force_model_guide.html#combining-force-models) |
| Bonded forces | The deformable particle model: area, volume, edge and bending energies, and surface tension. Three plastic variants. | [Deformable particles](https://cdelv.github.io/JaxDEM/auto_examples/deformable_particle_guide.html), [plasticity](https://cdelv.github.io/JaxDEM/auto_examples/rigid_elastic_viscoplastic_loading.html) |
| Global forces | Gravity. A force or a torque on one particle, also at a point of a rigid body. Your own force function, with its energy. | [Force manager](https://cdelv.github.io/JaxDEM/auto_examples/force_manager_guide.html) |
| Materials | `elastic`, `elasticfrict`, `cundallstrackparams`, `lj`. A `MaterialTable` holds the materials of a simulation. A matchmaker (`harmonic`, `linear`) gives the properties of a contact between two materials. | [Materials](https://cdelv.github.io/JaxDEM/auto_examples/materials_guide.html) |
| Colliders | Select the collider for the size, the density and the polydispersity of the system: `naive` for small systems, `cell_list` for similar particle sizes, `multi_cell_list` for a wide range of sizes, and `neighbor_list` for large or dense systems, with one of the others as its builder. | [Colliders](https://cdelv.github.io/JaxDEM/auto_examples/collider_guide.html) |
| Domains | `free`, `periodic`, `reflect` (a box of walls), `reflectsphere`, `leesedwards` (shear) | [Domains](https://cdelv.github.io/JaxDEM/auto_examples/domain_guide.html) |
| Integrators | Position: `verlet`, `euler`, `langevin`, `langevin_npt` (thermostat and barostat), `verlet_rescaling` (thermostat). Rotation: `spiral`, `verletspiral`. | [Integrators](https://cdelv.github.io/JaxDEM/auto_examples/integrator_guide.html) |
| Minimizers | `fire`, `damped_newtonian`, `conjugate_gradient`, or any other Optax optimizer | [Minimizers](https://cdelv.github.io/JaxDEM/auto_examples/integrator_guide.html#energy-minimizers) |
| Output | `VTKWriter` and `H5Writer` write in the background, so the simulation does not wait for the disk. Orbax checkpoints of the state and the system. | [VTK writer](https://cdelv.github.io/JaxDEM/auto_examples/vtk_writer_guide.html), [checkpoints](https://cdelv.github.io/JaxDEM/auto_examples/checkpoint_guide.html) |
| Analysis | Contacts and contact networks, stress tensor, pressure, packing fraction, rattlers, jamming protocols, Hessian and dynamical matrix, time correlations (mean squared displacement, scattering functions) | [Packing analysis](https://cdelv.github.io/JaxDEM/auto_examples/packing_analysis.html) |

The force laws, colliders, domains, integrators and writers are registries. It is easy to add your own: write one class and register it, and its name then works as a key. The [custom modules guide](https://cdelv.github.io/JaxDEM/auto_examples/custom_modules_guide.html) shows how.

## Performance

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/scaling-dark.svg">
    <img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/scaling-light.svg" width="100%" alt="Two log-log panels of particle-steps per second against the number of particles: JaxDEM and 8 other codes on the GPU, JaxDEM and 6 other codes on 6 CPU cores">
  </picture>
</p>

Spheres in a 3D periodic box at a packing fraction of 0.55, with a linear spring contact. A dotted line (walls) is a code without a periodic box: it runs the same spheres between spring walls. For "spheres only", `only_spheres=True` tells JaxDEM that no particle is part of a clump or a mesh, as the other codes assume. On the GPU, JaxDEM, LAMMPS (KOKKOS) and HOOMD-blue are the fastest codes.

The [benchmarks page](https://cdelv.github.io/JaxDEM/benchmarks/index.html) has 2D cases, frictional contacts, each collider and domain, and the history for each commit.

A full scene is slower than the benchmark. The landslide in the gallery has walls, fixed spheres and a free surface, and it runs at 194 million particle-steps per second. The hourglass runs at 48 million, because contact with a mesh costs more than contact between spheres. The polyhedra run at 30 million, because contact between two triangles costs more again.

## Installation

```bash
pip install JaxDEM                 # the DEM solver
pip install "JaxDEM[io]"           # with VTK, HDF5 and checkpoint output
pip install "JaxDEM[all]"          # with output and reinforcement learning
```

JaxDEM needs Python 3.12 or newer and JAX 0.9.1 or newer. The default JAX package runs on the CPU. For an NVIDIA GPU, install the CUDA build of JAX in the same command:

```bash
pip install "JaxDEM[io]" "jax[cuda13]"
```

On a CUDA GPU, the neighbor search and the contact forces run as [Pallas GPU kernels](https://cdelv.github.io/JaxDEM/auto_examples/installation_guide.html#gpu-acceleration-with-pallas), which JaxDEM compiles from your force law. You need nothing more than JAX.

The [installation guide](https://cdelv.github.io/JaxDEM/auto_examples/installation_guide.html) has the other backends and the setup for development. To get the current `main` branch, install from GitHub:

```bash
pip install "JaxDEM[io] @ git+https://github.com/cdelv/JaxDEM"
```

## Quick start

One thousand spheres fall in a closed box:

```python
import jax.numpy as jnp
import jaxdem as jdem

state = jdem.utils.grid_state(n_per_axis=(10, 10, 10), spacing=1.1, radius=0.5)
system = jdem.System.create(
    state=state,
    dt=1e-3,
    domain_type="reflect",
    domain_kw={"box_size": jnp.full(3, 20.0), "anchor": jnp.full(3, -4.0)},
    collider_type="cell_list",
    force_manager_kw={"gravity": jnp.array([0.0, 0.0, -9.81])},
)
state, system = jdem.System.initialize(state, system)

with jdem.VTKWriter(directory="frames") as writer:  # needs JaxDEM[io]
    for frame in range(200):
        state, system = jdem.System.step(state, system, n=50)  # 50 time steps in one compiled loop
        writer.save(state, system)
```

`System.step` runs the 50 time steps of a frame in one compiled loop. The writer saves each frame in the background, so the output does not interrupt the simulation. Open the `frames` folder in ParaView to see the result.

Each part of the system is an argument. For example, this is the same box with frictional grains and a neighbor list:

```python
sand = jdem.Material.create(
    "elasticfrict", young=1e4, poisson=0.3, density=1.0, mu=0.5, e=0.3, mu_r=0.1
)
system = jdem.System.create(
    state=state,
    dt=1e-3,
    mat_table=jdem.MaterialTable.from_materials([sand]),
    force_model_type="cundallstrack",
    collider_type="neighbor_list",
    collider_kw={"cutoff": 1.0, "skin": 0.2, "max_neighbors": 8},
    domain_type="reflect",
    domain_kw={"box_size": jnp.full(3, 20.0), "anchor": jnp.full(3, -4.0)},
    force_manager_kw={"gravity": jnp.array([0.0, 0.0, -9.81])},
)
```

<p align="center">
  <img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/quickstart.webp" width="100%" alt="Two boxes. On the left, a block of spheres falls, and the spheres fill the box. On the right, the same block falls, and the grains settle into a flat bed">
  <br>
  <sub>The two systems above, with the same run. On the left, the default contact is a spring without damping. The spheres keep their energy and fill the box. On the right, friction and inelastic contacts remove the energy, and the grains settle into a bed.
  <br>
  1,000 spheres · 10,000 time steps · <b>14&nbsp;s</b> and <b>10&nbsp;s</b></sub>
</p>

The [introduction](https://cdelv.github.io/JaxDEM/auto_examples/introduction.html) explains each step.

## Species, materials and force laws

Each particle has a material and a species. The material gives the properties of a contact: stiffness, friction and restitution. The species selects the force law. A `ForceRouter` holds one law for each pair of species, and a `LawCombiner` adds two or more laws into one. Here, wet grains have the friction law plus a liquid bridge. The bridge is not part of JaxDEM. It is a custom force law, the class `Bridge` of the [sandcastle script](https://github.com/cdelv/JaxDEM/blob/main/demos/sandcastle.py):

```python
quartz = jdem.Material.create("elasticfrict", density=2650.0, young=1.4e5, poisson=0.17, mu=0.5, mu_r=0.2, e=0.5)
steel = jdem.Material.create("elasticfrict", density=7850.0, young=4.0e5, poisson=0.29, mu=0.3, mu_r=0.05, e=0.6)
table = jdem.MaterialTable.from_materials([quartz, steel])

friction = jdem.ForceModel.create("cundallstrack")
soapy = jdem.LawCombiner(laws=(friction, Bridge(tension=0.030)))  # the sum of two laws
water = jdem.LawCombiner(laws=(friction, Bridge(tension=0.072)))

DRY, SOAP, WET = 0, 1, 2  # the species: what is between the grains
router = jdem.ForceRouter.from_dict(
    S=3,
    mapping={
        (DRY, DRY): friction,
        (SOAP, SOAP): soapy,
        (WET, WET): water,  # write soapy here, and the castle of sand in water falls
        (DRY, SOAP): friction,
        (DRY, WET): friction,
        (SOAP, WET): soapy,
    },
)

# Two pairs of grains that touch: a dry pair of quartz and a wet pair of steel.
pos = jnp.array([[0.0, 0.0, 0.0], [1e-3, 0.0, 0.0], [5e-3, 0.0, 0.0], [6e-3, 0.0, 0.0]])
state = jdem.State.create(
    pos=pos, rad=jnp.full(4, 5e-4), mat_table=table,
    mat_id=jnp.array([0, 0, 1, 1]), species_id=jnp.array([DRY, DRY, WET, WET]),
)
system = jdem.System.create(state=state, dt=2e-5, mat_table=table, force_model=router)
state, system = jdem.System.initialize(state, system)
print(state.force[:, 0])  # [ 0.  0.  0.00022619 -0.00022619]: the bridge pulls the wet pair together
```

<p align="center">
  <img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/sandcastle.webp" width="100%" alt="Four sandcastles side by side. The castle of dry sand flows flat, the castle of steel shot slumps, the castle of sand in soapy water loses its keep and then its towers, and the castle of sand in water stands">
  <br>
  <sub>Four castles come from one mold: the same 64,719 grains at the same places, 4 cm tall. The laws and the materials are those of the code above. Dry sand has friction only, and its castle flows flat. In water, a liquid bridge pulls two grains that touch with 19 times the weight of a sand grain, and the castle stands. Soap decreases the surface tension to 40%. That castle loses its keep, and then its towers. Steel shot in water has the same bridges, but a steel grain weighs three times as much, so its castle slumps.
  <br>
  258,876 grains · 61,104 floor spheres · 60,000 time steps · <b>2&nbsp;min&nbsp;54&nbsp;s</b> · 118 million particle-steps/s</sub>
</p>

The bridge is the fit of [Willett et al. (2000)](https://doi.org/10.1021/la000657y) for a small bridge of a liquid that wets the grains fully: a pull of 2πγR at contact, which decreases with the gap until the bridge breaks. One bridge holds 0.001 mm³ of liquid. The model has no viscous force, and a bridge also acts before the first contact.

The same two tools make a rock. In a bonded-particle model ([Potyondy and Cundall, 2004](https://doi.org/10.1016/j.ijrmms.2004.09.011)), cement holds each pair of spheres that touch, and a bond that breaks is a crack. Here the species of a sphere is its mineral, and the router holds one bond strength for each pair of minerals. The bond is a custom law too. The class `Bond` of the [granite script](https://github.com/cdelv/JaxDEM/blob/main/demos/granite.py) shows how to define a custom law with history:

```python
D = 1e-3  # diameter of a sphere (m)
# Four minerals: density (kg/m^3), Young's modulus (Pa), Poisson ratio (Farahmand and Diederichs 2015), volume fraction (Lan et al. 2010).
QUARTZ, FELDSPAR, PLAGIOCLASE, BIOTITE = range(4)
NAMES = ("quartz", "K-feldspar", "plagioclase", "biotite")
MINERALS = ((2650.0, 94.5e9, 0.08, 0.3), (2560.0, 69.8e9, 0.28, 0.4), (2630.0, 88.1e9, 0.26, 0.2), (3050.0, 33.8e9, 0.36, 0.1))
# The strength of the cement for each pair of minerals (MPa): rows and columns are quartz, K-feldspar, plagioclase, biotite.
STRENGTH = [[300, 120, 120, 60], [120, 240, 120, 60], [120, 120, 240, 60], [60, 60, 60, 120]]
STIFF, STRONG = 1.29, 1.08  # the calibration: one factor on the four moduli and one on the table of strengths
table = jdem.MaterialTable.from_materials(
    [jdem.Material.create("elasticfrict", density=rho, young=STIFF * young, poisson=nu, mu=0.5, e=1.0) for rho, young, nu, _ in MINERALS]
)
contact = jdem.ForceModel.create("cundallstrack")
router = jdem.ForceRouter.from_dict(
    S=4,
    mapping={(a, b): jdem.LawCombiner(laws=(contact, Bond(strength=STRONG * 1e6 * STRENGTH[a][b]))) for a in range(4) for b in range(a, 4)},
)

# A very small test. One sphere of each pair moves away from the other. The cement must break at the strength of the pair.
pairs = ((QUARTZ, QUARTZ), (QUARTZ, FELDSPAR), (QUARTZ, BIOTITE))
kind = jnp.array(pairs).ravel()
x, y = jnp.arange(6) % 2, jnp.arange(6) // 2
state = jdem.State.create(
    pos=jnp.stack([x * D, y * 5 * D, 0 * x], 1), rad=jnp.full(6, D / 2), vel=jnp.stack([0.05 * x, 0 * x, 0 * x], 1),
    mat_id=kind, species_id=kind, fixed=jnp.full(6, True), mat_table=table,
)
system = jdem.System.create(state=state, dt=3e-8, mat_table=table, force_model=router, domain_type="free")
state, system = jdem.System.initialize(state, system)
_, _, pull = jdem.System.trajectory_rollout(state, system, n=2500, save_fn=lambda state, system: -state.force[1::2, 0])
for (a, b), stress, last in zip(pairs, pull.max(0) / (jnp.pi * D**2 / 4) / 1e6, pull[-1]):
    print(f"{NAMES[a]}-{NAMES[b]}: the cement holds up to {stress:.0f} MPa, then {abs(last):.0f} N")
```

<p align="center">
  <img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/granite.webp" width="100%" alt="A core of granite between two platens: a cut through the core with the four minerals and the broken bonds in yellow, and the stress on the platens against the strain">
  <br>
  <sub>A core of granite, 40 mm by 80 mm, breaks between two platens. The picture is a cut through the axis, and a yellow line is a broken bond. The boundaries between two minerals break first. Then the cracks join, and the core fails at 209 MPa. Two factors are fitted to the laboratory tests of Lac du Bonnet granite (<a href="https://doi.org/10.1016/j.ijrmms.2009.05.008">Wang and Tonon, 2009</a>): one for the Young's modulus (69 GPa) and one for the strength (200 to 216 MPa).
  <br>
  117,997 spheres · 351,142 bonds · 75,000 time steps · <b>3&nbsp;min&nbsp;7&nbsp;s</b> after 91 s for the mold · 53 million particle-steps/s</sub>
</p>

## Batches

A function that builds a simulation is a JAX function, so `jax.vmap` makes a batch of simulations from it. This is the experiment of the animation below: sixteen rotating drums, each at its own speed. The [drums script](https://github.com/cdelv/JaxDEM/blob/main/demos/sweep.py) has the geometry and the material of one drum:

```python
def drum(omega):
    """One drum that turns at the angular velocity omega."""
    radius = jnp.where(jnp.arange(len(bed)) % 2 == 0, 0.42, 0.54)  # two grain sizes
    state = jdem.State.create(pos=bed, rad=radius, mat_table=sand)
    state = jdem.State.add_clump(  # the wall: one rigid body with a fixed angular velocity
        state, pos=jnp.tile(center, (len(wall), 1)), pos_p=wall - center, rad=jnp.full(len(wall), 0.5),
        ang_vel=jnp.array([0.0, -omega, 0.0]), mass=jnp.asarray(1e3), inertia=jnp.full(3, 1e5),
        fixed=jnp.ones(len(wall), bool),
    )
    system = jdem.System.create(
        state=state, dt=1e-3, mat_table=sand, force_model_type="cundallstrack",
        domain_type="periodic", domain_kw={"box_size": box, "anchor": -box * jnp.array([0.5, 0.0, 0.5])},
        collider_type="neighbor_list",
        collider_kw={"cutoff": 1.1, "skin": 0.5, "max_neighbors": 12, "secondary_collider_type": "cell_list"},
        force_manager_kw={"gravity": jnp.array([0.0, 0.0, -G])},
    )
    return jdem.System.initialize(state, system)

speed = jnp.logspace(jnp.log10(0.14), jnp.log10(2.0), 16)      # as a fraction of the critical speed
states, systems = jax.vmap(drum)(speed * jnp.sqrt(G / R))      # sixteen drums
states, systems = jdem.System.step(states, systems, n=53_000)  # sixteen simulations in one compiled loop

above = (states.pos[:, : len(bed), 2] > 0).mean(axis=1)        # the part of each bed above the axis
print((100 * above).round().astype(int))  # [ 2  1  3  4  4  5  6  6  9 10 11 15 44 49 47 64]
```

The last four drums turn faster than the critical speed. There the grains stay on the wall, and about half of each bed is above the axis.

<p align="center">
  <img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/sweep.webp" width="100%" alt="Sixteen rotating drums of grains, each at a different speed">
  <br>
  <sub>Sixteen drums turn at sixteen speeds in one <code>vmap</code> call. Each label is the speed as a percent of the critical speed, at which the centrifugal force at the wall is equal to the weight. A slow bed slides down its own slope. A faster bed throws its grains, and a ball mill uses this regime to grind ore. Above the critical speed, the grains stay on the wall. <a href="https://cdelv.github.io/JaxDEM/auto_examples/batched_granular_experiments.html">Batching example</a>
  <br>
  16 drums · 2,863 grains and 1,570 wall spheres in each · 53,000 time steps · <b>80&nbsp;s</b> · 97 million particle-steps/s</sub>
</p>

One drum alone takes 30 s: 20 s to compile and 10 s to run. Sixteen drums one after the other take 182 s in one process. The batch takes 80 s, which is 2.3 times faster, because one drum of 4,433 spheres does not fill the GPU. The batch is also less code. One `vmap` call replaces the loop over the runs, the sixteen speeds are one array, and each result comes back as one array with an axis for the drums.

A batch can also go across devices. The [multi-GPU guide](https://cdelv.github.io/JaxDEM/auto_examples/multi_gpu_guide.html) shows how to shard a batch of simulations.

## Gradients

The derivative transformations apply to a simulation in the same way. This example is a design problem: which masses make a crystal focus a pulse on one point? `jax.grad` gives the derivative of the kinetic energy at the target with respect to each mass, through each time step.

```python
import jax
import jax.numpy as jnp
import jaxdem as jdem

nx, ny, a = 40, 24, 0.95  # a crystal of 960 disks that press on each other
i, j = jnp.meshgrid(jnp.arange(nx), jnp.arange(ny), indexing="ij")
pos = a * jnp.stack([i * 3**0.5 / 2, j + 0.5 * (i % 2)], -1).reshape(-1, 2)
vel = jnp.zeros_like(pos).at[:, 0].set(jnp.exp(-(((i.ravel() - 5) / 2) ** 2)))  # a pulse
target = jnp.linalg.norm(pos - jnp.array([24.0, 11.0]), axis=1) < 2.0
cell = {"box_size": a * jnp.array([nx * 3**0.5 / 2, ny])}
system = jdem.System.create(state_shape=pos.shape, dt=1e-3, domain_type="periodic", domain_kw=cell)

def energy_at_target(mass):
    state = jdem.State.create(pos=pos, vel=vel, rad=jnp.full(nx * ny, 0.5), mass=mass)
    state, _ = jdem.System.step(*jdem.System.initialize(state, system), n=200)
    return 0.5 * jnp.sum(mass[target] * jnp.sum(state.vel[target] ** 2, -1))

slope = jax.jit(jax.value_and_grad(energy_at_target))  # 960 derivatives through 200 time steps
mass = jnp.ones(nx * ny)
for step in range(41):
    energy, grad = slope(mass)
    mass = jnp.clip(mass + 0.05 * jnp.sign(grad), 0.5, 2.0)  # each mass stays between 0.5 and 2
    if step % 10 == 0:
        print(f"gradient step {step:2d}: kinetic energy at the target {energy:.2f}")
```

<p align="center">
  <img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/lens.webp" width="100%" alt="A flat pulse crosses a crystal of beads. A pattern of heavy and light beads grows over the gradient steps. Then the same pulse closes on one point and makes a spike">
  <br>
  <sub>A pressure pulse crosses a crystal of 14,720 disks. The height and the glow of a disk show its kinetic energy, and the color shows its mass. First each disk has the same mass: the pulse stays flat and passes the target (the ring). Then <code>jax.grad</code> differentiates the kinetic energy of the target after the last time step with respect to each mass, through all 900 time steps. 200 gradient steps set each mass between 0.5 and 2, and the picture shows the last time step for each of them. In the crystal that comes out, the same pulse closes on the target. The 14 target disks then hold 34% of the initial kinetic energy of the pulse, 15 times what the flat pulse brings. <a href="https://cdelv.github.io/JaxDEM/auto_examples/infer_contact_stiffness.html">Differentiation example</a>
  <br>
  14,720 disks · 900 time steps · 200 gradient steps · <b>34&nbsp;s</b> · 93 million differentiated particle-steps/s</sub>
</p>

Forward mode (`jax.jacfwd`) works with each collider. Reverse mode (`jax.grad`) works with the `naive` collider, with the neighbor list, and with a cell list that has `static=True`. It does not work with the default cell list, because that one uses `while` loops, and JAX cannot differentiate those in reverse mode. Reverse mode stores each time step, so its memory use grows with the length of the run. `jax.checkpoint` decreases that memory at the cost of more computation: with it, the 200 gradient steps of the animation use 0.3 GB of GPU memory.

## Reinforcement learning

The optional `JaxDEM[rl]` package has environments where the agents are DEM particles, actor-critic models, a PPO trainer and a [PufferLib](https://github.com/PufferAI/PufferLib) wrapper. An environment is a JaxDEM simulation, so `vmap` runs many episodes in one batch on the GPU. Start with the [reinforcement learning introduction](https://cdelv.github.io/JaxDEM/auto_examples/intro_to_rl.html).

<p align="center">
  <img src="https://raw.githubusercontent.com/cdelv/JaxDEM/main/docs/source/_static/readme/gears.webp" width="100%" alt="Three gear robots roll together on a floor. One climbs on a second one, the third climbs over the two, and they stand as a tower of three. Six small panels show other episodes: four end as a tower and two do not">
  <br>
  <sub>Three gear robots build a tower. Each gear is one rigid body of 120 spheres with one motor and one magnet. The magnets pull two gears together when they are near. One policy drives each gear. It reads the motion of its gear and 32 range readings, and it sets the motor voltage. No gear has an assigned site: to reach the upper sites, a gear climbs over the others while they hold it. The policy is a recurrent actor-critic network, trained with the PPO trainer of JaxDEM. The large panel is one test episode. The small panels are the first six test episodes of 128, and the tower stands at the end in 103 of the 128.
  <br>
  128 episodes · 3 gears of 120 spheres in each · 240,000 time steps · <b>118&nbsp;s</b> · 96 million particle-steps/s</sub>
</p>

## What JaxDEM cannot do (yet)

- Other shapes, such as superquadrics or level sets.
- Some of the popular force models. They are not implemented yet, but it is easy to define your own force law: the [custom modules guide](https://cdelv.github.io/JaxDEM/auto_examples/custom_modules_guide.html) shows how.
- Adding or removing particles from the simulation is not supported currently.
- Heat transfer, electrostatics, wear, and coupling to a fluid solver.
- More than one device for one simulation. [Sharding](https://cdelv.github.io/JaxDEM/auto_examples/multi_gpu_guide.html) works on the batch axis only: it puts the simulations of a batch on two or more devices, but it does not divide one simulation.

## Timings

Each time and each throughput in this README comes from one laptop, except for the last three animations of the gallery:

| | |
| :-- | :-- |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12 GB |
| CPU | Intel Core Ultra 9 285H |
| Software | Fedora Linux 44, Python 3.14, JAX 0.11.0 with CUDA 13 |
| JaxDEM | commit [`3dfc9d0`](https://github.com/cdelv/JaxDEM/commit/3dfc9d00) |
| Precision | single. The jamming example uses double. |

The flocks, the crawling cells and the liquid near the glass transition ran on a desktop with an NVIDIA GeForce RTX 4090, 24 GB, and an Intel Core i9-13900KF, with Ubuntu 22.04, Python 3.12, JAX 0.9.2 with CUDA 12, and JaxDEM at commit [`863e8a3`](https://github.com/cdelv/JaxDEM/commit/863e8a30). The liquid uses double precision.

A time is the wall-clock time of the simulation loop, from the first time step to the last. It includes the JIT compilation and the transfer of the frames to the VTK writer. It does not include the construction of the initial state or the rendering of the animation. Each simulation ran alone on the GPU.

The throughput next to a time is the number of spheres in the simulation, times the number of time steps, divided by the time of those steps. A batch counts the spheres of all its simulations. The count includes the fixed spheres of walls and floors, and each vertex of a mesh. This throughput does not include the compilation time.

## Citing

If you use JaxDEM in your research, cite the repository:

```bibtex
@software{jaxdem,
  author = {del Valle, Carlos Andres and McCraw, Marshall},
  title  = {{JaxDEM}: a discrete element method library in {JAX}},
  url    = {https://github.com/cdelv/JaxDEM},
  year   = {2025},
}
```

## License

JaxDEM has the [BSD 3-Clause license](https://github.com/cdelv/JaxDEM/blob/main/LICENSE).
