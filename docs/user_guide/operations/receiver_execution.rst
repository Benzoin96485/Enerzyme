Memory and replay for short-range models
========================================

Start with a fixed model and a representative input size. First check its
:doc:`source contracts and deployment errors <../models/recipe_assessment>`.
Then choose the measurement that corresponds to the constraint you face.

* For a memory limit, try **receiver tiles** on CPU or CUDA. This can make
  a large graph fit at the cost of recomputing edge features.
* For repeated work on a fixed composition, test **CUDA Graph replay**
  against ordinary execution on the same device. The positions, pairs
  and image offsets can change between calls.
* For MD, time the **full calculator** with its actual neighbor list,
  including misses, and check the forces. A short trajectory helps
  diagnose numerical differences. Longer stability studies need more
  initial conditions and time steps.

These choices are opt-in. Use one schedule at a time. No new packages or
changes to the model's parameter layout are required.

Bound the size of edge intermediates
------------------------------------

Consider a message function :math:`m_{ij}`, a neighborhood
:math:`\mathcal N_i` and a scalar logit :math:`s_{ij}`. For example,

.. math::

   h_i = \sum_{j\in\mathcal N_i}m_{ij},\qquad
   a_i = \frac{\sum_{j\in\mathcal N_i}\exp(s_{ij})m_{ij}}
              {\sum_{j\in\mathcal N_i}\exp(s_{ij})}.

A receiver partition evaluates every term for a given :math:`i` together.
Each tile sees the complete sender table. This preserves the denominator,
the node degree and any combination of the supported reductions. A node
projection before the messages and a node update after them run once per
graph. An eligible linear bank of radial filters is materialized by tile
and by output slice.

The compiler follows typed input roles and data dependencies. It checks
the cut and its lowered operations. A change of incidence or random
draw order rules out this partition. A node-only initializer remains
outside the cut. An unsorted input is stably grouped by receiver.
Explicit edge state is restored to the original order before the next
block. This can keep one additional full edge tensor alive.

A spherical message can read one feature table at both endpoints,
rotate into an edge frame, mix orders, then rotate back before reduction.
For a receiver tile starting at node :math:`a`, both reads use global
indices :math:`i,j` and the output row is :math:`i-a`. Wigner matrices,
species and radial features follow the same edge permutation. A
neighbor softmax still sees all keys for that receiver. Try
``example/compiler/attention_so2.yaml`` for a small example with tied
weights. The eSCN and eSEN recipes exercise the node initializer and
carried edge features, respectively.

A residual can also initialize the reduction itself. Suppose a program
uses ``split_widths`` to separate two gates and a scalar message.
For an irreducible block of degree :math:`\ell` and copy :math:`c`,
``irreps_scale`` uses one scalar for all :math:`2\ell+1` components.
A typical edge message and update are

.. math::

   m_{ij,\ell c}=u_{ij,\ell c} h_{j,\ell c}
                  +v_{ij,\ell c} Y_{\ell c}(\widehat r_{ij}),\qquad
   h'_{i,\ell c}=h_{i,\ell c}+\sum_{j\in\mathcal N_i}m_{ij,\ell c}.

The same table supplies global senders and the initial rows of
``index_add_receiver``. The scheduler slices only the latter. An isolated
row keeps its initial value. Accumulating into zero first can change the
answer. In FP32 with sequential additions, :math:`(10^8-10^8)+1=1`
while :math:`10^8+(-10^8+1)` rounds to zero. A parallel reduction can
still reorder contributions. Measure repeated force-loss derivatives.

With :ref:`the optional XequiNet components <xpainn-install>`, a
65,536-edge target let the xPaiNN recipe differentiate a force loss on a
23,558-atom DHFR snapshot with 1,029,204 directed edges. This example uses the full set
of water coordinates without periodic images. A backward pass through
the energy and forces took 6.51 s and peaked at 12,441 MiB above the
initial allocation on a 32 GiB V100. The unpartitioned paths ran out
of device memory. With a smaller graph, tiling can cost time. Check
the peak memory and whether the plan actually ran.

One neighborhood larger
than the requested edge count runs intact. The edge count is a target
for intermediate sizes. Other tensors, including the input graph and
derivatives, still contribute to peak memory.

Use the familiar named configuration. These are the relevant fields of
one Modelhub entry.

.. code-block:: yaml

   architecture: PaiNN
   build_params:
     block_backend: recipe
     fuse_layers:
       receiver_tile_edges: 131072

Or use Python on a built model. The following example also retains the
first region's intermediates through the reverse pass. Retaining more can
reduce recomputation and increase peak allocation.

.. code-block:: python

   from enerzyme.certification import load_model
   from enerzyme.models.mp.fusion import FusionPolicy, compile_layers
   from enerzyme.models.mp.recipe import analyze_rewrites

   model = load_model("painn", block_backend="recipe", init_seed=43)
   policy = FusionPolicy(receiver_tile_edges=131072, retain_regions=[0])
   compile_layers(model, policy=policy)
   print(model.layer_plan.receiver_plan.describe())
   print(analyze_rewrites(model, layers=model.layer_plan)["status"])

The indices refer to the printed list of regions. If the graph fits in one
tile no split is needed. Hooks, autocast or an incompatible differentiation
path can also leave the ordinary program in charge. A source proof is
conditional on these guards.

Training on forces
~~~~~~~~~~~~~~~~~~

Consider a deterministic tile :math:`y=f(u)`, where :math:`u` collects
the input features, geometry and parameters. With :math:`g=\partial E / \partial y`, the force calculation needs a vector-Jacobian product

.. math::

   p(u,g) = Df(u)^{\mathsf T}g.

Recomputing :math:`f` alone can still leave every tile's derivative
activations live until the force loss. In training, an unretained tile
also checkpoints :math:`p`. The parameter backward pass recomputes the
local product and differentiates

.. math::

   D_{(u,g)}p(u,g)^{\mathsf T}v
      = \nabla_{(u,g)} \langle v,p(u,g)\rangle

for the incoming derivative :math:`v`. Differentiating with respect to
:math:`g` is necessary when later layers are nonlinear. Repeated arguments
are independent at the tile boundary. The outer graph adds their
contributions to a shared feature or parameter. This also handles paths
that use the same weights for a node projection and an edge operation.
The saved boundary tensors and the full sender table still cost memory.

In evaluation, or for unsupported parameter layouts and parameter hooks,
tiles use PyTorch's non-reentrant checkpoint. Keep parameters, buffers,
execution mode and hooks fixed until backward finishes. The recomputation
preserves the forward channel kernel choice even when a force loss runs
outside its original context. Check the full loss on the target hardware.
For example, combine the two opt-in schedules on an eligible CUDA model.

.. code-block:: python

   from enerzyme.models.mp.nn.md_kernels import channel_product_kernels

   model.train()
   model.zero_grad(set_to_none=True)
   with channel_product_kernels("segmented") as dispatch:
       prediction = model(batch)
   (prediction["Fa"] - force_labels).square().mean().backward()
   print(dispatch)

The counters include recomputation. A kernel may do no work on a model
without channel-preserving products. Use :doc:`performance` to check speed
and numerical agreement before committing to a configuration. The
edge budget is a target for the number of edges in a tile. Always
check peak allocation separately from this count.

.. _local-energy-tiles:

Recompute the entire atomic energy
----------------------------------

A stronger condition lets a tile keep **all layers** of an atomic
energy together. Ask whether removing the edges of every other receiver
can change :math:`E_i`. The initial species of atom :math:`j` is still
available at :math:`i`. An embedding updated by summing the edges of
:math:`j` is no longer available there. Repeating the same block can
therefore change the answer.

.. code-block:: bash

   enerzyme assess example/compiler/first_network.yaml
   enerzyme assess allegro --block-backend recipe

The JSON field ``local_energy_tiles`` reports eligibility for this
execution method. It has no effect on quality limits. In the first
example, change ``schedule: [exchange]`` to ``schedule: [exchange,
exchange]`` in a copy and check again. The second use of ``sender``
reads an already pooled state. Both programs are valid. Only the first
can drop the other centers' neighborhoods. Reading the updated state at
the **receiver** can remain local, as can an edge softmax normalized
over that receiver's complete neighborhood.

For a partition :math:`\{I_b\}` of all receivers let

.. math::

   E_b = \sum_{i\in I_b} E_i,\qquad
   F_b = -\nabla_R E_b,\qquad
   E = \sum_b E_b,\qquad F = \sum_b F_b.

Each :math:`F_b` includes forces on **all** atoms. For any scalar loss
of the totals, the parameter gradient is

.. math::

   \nabla_\theta \mathcal L =
   \sum_b \left[
     (\partial_\theta E_b)^\mathsf{T}\,\partial_E\mathcal L
     + (\partial_\theta F_b)^\mathsf{T}\,\partial_F\mathcal L
   \right].

The first pass assembles the atomic energies in their original order
and accumulates all force contributions. The usual energy reduction
respects the batch. Backward recomputes one tile at a time using the
adjoints of the **global** loss. Applying the force loss separately to
each tile would lose cross terms on shared neighbors.

.. code-block:: python

   import torch
   from enerzyme.certification import load_model
   from enerzyme.models.mp.fusion import compile_layers
   from enerzyme.models.mp.recipe import local_energy_forces, require_center_local

   net = load_model("allegro", block_backend="recipe", init_seed=43,
                    dtype=torch.float32).train()
   compile_layers(net)
   require_center_local(net)

   def train_step(batch, energy, forces):
       net.zero_grad(set_to_none=True)
       pred = local_energy_forces(net, batch, tile_edges=131072)
       loss = (pred["E"] - energy).square().mean()
       loss = loss + (pred["Fa"] - forces).square().mean()
       loss.backward()
       return loss.detach()

Pass a dictionary containing ``Ra``, ``Za``, ``idx_i``, ``idx_j``,
``N`` and ``batch_seg`` on the model device. Use the model's input
precision. A model with ``precision_input_dtype=torch.float64`` needs
FP64 coordinates and offsets even when its weights are FP32. A separate
radial precision span can widen the selected distances and radial basis
because it retains the original neighbor mask and processes each edge
independently. Spans extending into Core steps remain unsupported.

Keep labels separate. Supply constant Cartesian ``offsets`` for
periodic pairs. This call differentiates at fixed image offsets and
rejects coordinate gradient hooks. Use the full model to differentiate
a deformation of the cell. Each directed image stays with its receiver. An
oversized neighborhood runs intact even if it exceeds ``tile_edges``.
The function returns ``Ea``, ``E`` and ``Fa``. Keep the model,
batch, hooks and mode fixed until backward finishes.

An optional ``StandardZBLRepulsionEnergy`` or
``ScreenedZBLRepulsionEnergy`` immediately before ``EnergyReduce`` stays
local. Each directed image contributes its half-pair energy to its
receiver. Both the neural term and ``E_zbl_a`` contribute to the tile's
forces. The final reduction adds both terms once, after any neural
scale and shift. Atoms without edges keep their reference energy.
For a wholly empty pair graph, the unused edge-network parameters
keep ``grad=None``, so AdamW skips their weight decay.

The checks follow dependencies through the typed schedule, including
additional state fields. They verify the input and output layers, the
source symmetry contracts and the lowering used for this call. A
frequency-scaled embedding gradient, for instance, can give identical
forces and a different gradient after partitioning. The check rejects
that configuration. This implementation accepts a narrow set of standard
short-range layers and a static plan in eager training. Failure to
verify a layer leaves the ordinary model available.

On a V100 with 32 GiB, a 23,558-atom periodic DHFR water box had
1,194,232 directed edges. For a two-layer Allegro model at
:math:`\ell_{\max}=3`, neither full-graph training path fit in memory.
With ``tile_edges=265000`` and the optional
:ref:`polynomial channel schedule <polynomial-channels>`, the measured
peak increase was 9.73 GiB. With 500,000 edges it was 18.15 GiB.
The corresponding times were 1.71 and 1.70 seconds per energy, force and
backward step. These exclude neighbor construction and the optimizer.
On 13,241 atoms the full path fit and was faster. Choose tiles for
memory pressure and measure the new operating point. See the
`official controls and the FP64 check <https://github.com/Benzoin96485/Enerzyme/blob/devel/scripts/benchmarks/architectures/allegro.md>`_
for the gradient that disagreed in the full FP32 publisher run.

Replay current neighbors
------------------------

A graph recording fixes buffer addresses and sizes. For a capacity
:math:`C`, active rows retain their current receiver :math:`i`. If there
are :math:`N` atoms, an unused row gets the extra reduction index
:math:`N`. Its geometry comes from a valid pair so that normalization and
radial functions see finite inputs. The extra reduction result is dropped
before the node update. In particular, zeroing a message alone would
leave an unwanted term in the attention denominator.

The cut also covers an edge-derived **initial node feature**. A harmonic
seed, for example, must use
:math:`h_v^{(0)}=\sum_{e:\tilde i_e=v} w_eY(\hat r_e)`.
A subsequent block could otherwise send padding back to real atoms.
The same rule applies to degree embeddings with a fixed divisor or a
neighbor count. A receiver mean uses the count in that receiver's own
bucket. An independently changed reducer needs a new check.

When the same node table occurs at both endpoints, the compiler
separates the index used to read a physical atom from the index used
to write the reduction. This matters in the fused SO(2) frame
rotation as well as in attention. For example, the bound eSCN,
Equiformer V2, Equiformer V3 and eSEN blocks can read a common node
table while writing to a receiver tile or a padded output. A factor
:math:`x_v\sum_e w_e` can be pulled outside a sum only on matching
rows. When the layouts differ, gather :math:`x_{i_e}` before reducing.

A block may have several dependent sums, as in the
:download:`two-hop example <../../../example/compiler/two_hop_channels.yaml>`.
Let :math:`s_e` denote the sender of edge :math:`e`,
and :math:`\tilde i_e=i_e` when active and :math:`N` otherwise.
At **each** pass the compiler forms

.. math::

   h^{(t+1)}_v=\sum_{e:\tilde i_e=v}
   \phi_t\left(h^{(t)}_{i_e},h^{(t)}_{s_e},b_e\right),
   \qquad 0\le v<N .

The gather uses the original physical endpoints. The extra row is sliced
off immediately after each sum, so no later gather can read it and its
adjoint is zero. The compiler checks that the redirected index and enlarged
size reach only recognized sums and that all intervening maps are local.
This permits replay of the whole block. Splitting its first neighborhood
into independent tiles would lose the second pass's dependence on
neighboring environments.

For an energy and force request on one system, supply the **current**
candidate list on every call. It must contain every neighbor needed by
the potential. Use zero-based long indices, Cartesian offsets with the
same length unit as positions, and a consistent device and dtype.

.. code-block:: python

   from enerzyme.models.mp.replay import RadiusGraphReplay

   # net is a trained, eligible CUDA model. first is a model input dict.
   replay = RadiusGraphReplay(net.eval(), first, edge_capacity=capacity)
   for batch in snapshots:
       energy, forces = replay(batch["Ra"], batch["idx_i"], batch["idx_j"],
                               batch.get("offsets"))
   print(replay.hits, replay.misses)

In an energy-and-force evaluation the last scalar force readout can
free saved activations during the coordinate derivative. Ordinary
model calls still allow another backward through the energy. The ASE
and radius replay paths can consume a single derivative when the
model is in evaluation mode and there are no observing hooks.
Additional heads, ensemble energies, custom force layers and autocast
retain their original readout behavior. A joint stress request uses
its own derivative path.

The recipe control in ``bench_replay`` also requests a single
derivative. Older files without ``recipe_readout`` timed a direct
model call that could retain activations. Repeat those measurements
before comparing memory or attributing a difference to replay.

This records a private frozen snapshot. Changing the original weights
requires a new capture. Keep the species, order, number of atoms, image
convention and arithmetic settings fixed. Serialize calls on one stream
outside inference mode and autocast. With an explicit capacity the
compiler requires a supported receiver program, one strict short-range
graph, row-local basis functions and atom-only readouts. The initial
list must fit and contain an active edge. Subsequent empty or oversized
lists retry ordinary execution on the snapshot. Without a capacity the
recording also requires the candidate count and the membership mask
to stay the same for a hit. Equal lengths alone do not identify a graph.

Build the recipe with the operations that will actually run. Replacing
an edge map by a softmax over all edges, for instance, lets padding
change the scores of real edges. A change to the module types invalidates
the original lowering. The receiver planner checks the installed types
when it builds a plan and again before splitting a batch into tiles.
Rebuild from the modified source and recapture any CUDA graph. The
structural check cannot detect arbitrary changes to Python behavior
within one module type.

Packing a graph with a neighbor skin
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A neighbor list may extend well beyond the physical radius. When that
happens, try two capacities. Set ``edge_capacity`` to the number of
candidate slots :math:`C` and ``active_capacity`` to the number of
short-range slots :math:`R`, with :math:`0<R\le C`. Both count directed
images across the whole input. Fit them on a pilot sequence using the
same cutoff predicate, precision and skin as deployment. Inspect the
largest counts for each limit, which may occur on different frames.

.. code-block:: python

   # Illustrative pilot limits for Si8 with a 6 Å cutoff and 0.75 Å skin.
   replay = RadiusGraphReplay(net.eval(), first,
                              edge_capacity=576, active_capacity=376)

Geometry uses all :math:`C` candidate slots. Let :math:`n` be the
supplied count and :math:`d_j` the current distance in slot :math:`j`.
The ordered short-range list uses a prefix sum and an upper bound

.. math::

   a_j = [j<n]\,[d_j<r_c],\quad p_j = \sum_{i=0}^{j} a_i,\quad
   s_k = \min\{j:p_j>k\},\quad
   0 \le k < \min(R,p_{C-1}).

Slot :math:`k` reads candidate :math:`s_k`. This preserves the input
order and multiplicities. Surplus slots borrow the first valid geometry
and send their reductions to the private receiver. Only :math:`R` rows
reach the short-range model. Gradients flow through the selected
coordinates and image offsets for this fixed membership. The selector
does not smooth a discontinuity of the underlying model.

The capture example must fit both limits and contain a short-range pair.
On a subsequent empty graph or overflow of **either** limit, the call
retries the complete current graph on the same model. No contact is
discarded. The next frame can still hit. A scan and a lookup per slot
cost time, so compare with the single-capacity run on held-out frames,
including capture, misses and peak allocation. Omit ``active_capacity``
to keep the original execution without packing.

For ASE, compare the original calculator with an independently captured
one on the same trajectory. This example assumes a trained short-range
recipe that accepts all 420 directed non-self pairs of a 21-atom molecule.

.. code-block:: bash

   enerzyme benchmark-ase model_dir frames.extxyz --device cuda --dtype float32
   enerzyme benchmark-ase model_dir frames.extxyz --device cuda --dtype float32 \
     --replay-edges 420 --json

.. code-block:: python

   from enerzyme.tasks.calculator import get_calculator

   calc = get_calculator("model_dir", device="cuda", dtype="float32")
   atoms.calc = calc.with_force_replay(atoms, edge_capacity=420)
   print(atoms.get_potential_energy(), atoms.get_forces())
   print(atoms.calc.force_replay_counts)

This calculator supports energy and forces. Capture each trajectory
separately. For periodic atoms provide the usual cutoff list and a radius
covering the model cutoff. Count image neighbors and any skin allowance
when setting capacity. The benchmark compares every warmup frame in eV
and eV/Å, reports capture time separately and counts hits and misses over
timed rounds. Check these errors against application budgets.

To test packing, supply ``--active-capacity`` together with
``--replay-edges`` or pass ``active_capacity`` alongside
``edge_capacity`` to ``with_force_replay``. Count all directed pairs
from the calculator, including any skin and periodic images.

Include the periodic stress
---------------------------

For one fully periodic structure, ``PeriodicStressReplay`` records the
:doc:`joint force and stress derivative <../models/recipe_measurements>`.
The input cell has lattice vectors in rows. Pass the current Cartesian
image shifts as well as the cell, even if the integer image indices are
unchanged. Supply a fresh candidate list from your neighbor builder at
each step.

.. code-block:: python

   from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
   from enerzyme.models.mp.replay import PeriodicStressReplay

   with md_inference_kernels():
       run = PeriodicStressReplay(net.eval(), first)
       for frame in frames:
           energy, forces, stress = run(frame["Ra"], frame["idx_i"], frame["idx_j"],
                                        frame.get("offsets"), frame["cell"])
   print(run.hits, run.misses)

Keep the same species order, image convention and arithmetic. The
returned stress is the full tensor, positive for tension. For Cartesian
positions :math:`R`, cell :math:`H`, offsets :math:`D` and forces
:math:`F`, a right deformation of all three row arrays gives

.. math::

   \sigma =
   \frac{-R^\top F + H^\top\partial_H E + D^\top\partial_D E}
        {|\det H|}.

The partial derivatives treat these arrays as independent inputs.
Omit the last term if there are no offsets. For a single atom interacting
with its own periodic images, :math:`F` can vanish while
:math:`D^\top\partial_D E` is nonzero. An independent check strains
all three arrays together and takes centered energy differences for
each of the nine elementary deformations.

By default a changed pair count or strict cutoff mask triggers ordinary
execution on the frozen snapshot. For a checked receiver program, set
a capacity based on an **earlier** segment of the trajectory.

.. code-block:: python

   capacity = max(len(frame["idx_i"]) for frame in pilot)
   with md_inference_kernels():
       run = PeriodicStressReplay(net.eval(), pilot[0], edge_capacity=capacity)
       for frame in held_out:
           energy, forces, stress = run(frame["Ra"], frame["idx_i"], frame["idx_j"],
                                        frame.get("offsets"), frame["cell"])
   print(run.hits, run.misses)

A capacity covers candidate rows, including any outside the cutoff.
Unused rows copy valid geometry during the forward pass and reduce into
the private receiver. Their offset gradients are zero. Shorter lists
also clear old offset values before computing the virial. A frame can
still miss if it has no active pair or exceeds capacity. A model
requiring explicit triplets or an unverified edge readout cannot use
this mode. A schedule that bypasses a required reduction is rejected.
Use untiled inference for the :ref:`optional frozen kernels <frozen-geometry-replay>`.

Test both hits and misses, including strained cells. Record capture cost,
peak memory, hit fraction and total step time on held-out frames.
``PeriodicStressReplay`` accepts the same optional ``active_capacity``.
For periodic checks, compare all nine stress entries on a changed cell
and on a return to the original cell after overflow. A correct net force
on a self-image pair alone cannot validate its offset derivative.

Increasing capacity makes every hit more expensive when extra rows
are processed. For setup time :math:`C` and representative mean step
times :math:`t_0,t_1` including misses, the estimated number of calls
needed to recover setup is :math:`C/(t_0-t_1)` only when :math:`t_1<t_0`.
Include pilot and neighbor construction times when budgeting an MD run.

In one test we used a 0.75 Å neighbor margin, estimated two capacities
from four frames and measured eight later frames. On LiF with 64 atoms
the published OAM checkpoint needed 11,104 candidate slots and 6,632
short-range slots. With shared frozen weights in both captures, the
median wall-time ratio for joint energy, force and stress was 1.98 on
PyTorch 2.5.1 and 2.04 on 2.13.0, both on a V100. The incremental peak
during recording fell by 902 MiB, while retained allocations rose by
about 6 MiB. These step times exclude neighbor construction and capture.

The same change gave 1.09 on a seeded EquiformerV3 and 1.08–1.11 on a
seeded PaiNN on LiF. Both had a 5 Å cutoff and 6,008 versus 5,208 slots.
On eight-atom Si the PaiNN result did not consistently exceed the spread
between two identical runs. Use a second capture of the original setup
to measure that spread, reversing the recording and execution order.

For example, we replayed frozen EquFlashV2 OAM on three 8-atom,
1 fs trajectories. The first 16 frames supplied the modal and maximum
candidate counts. Both captures started on the first modal frame.
The next 85 frames gave the following counts on V100 with both
PyTorch 2.5.1 and 2.13.0, in both capture orders.

.. list-table:: Joint energy, force and stress evaluations
   :header-rows: 1

   * - Cell
     - Modal / maximum
     - Both hit
     - Only capacity hit
     - Both retried
   * - Si
     - 366 / 368
     - 4
     - 81
     - 0
   * - LiF
     - 808 / 808
     - 10
     - 42
     - 33
   * - MgO
     - 736 / 736
     - 85
     - 0
     - 0

On common hits, fixed time divided by capacity time was 0.989–0.998.
The gain came from avoiding retries. For LiF the observed prefix
maximum still missed 33 calls. Replacing an existing fixed capture
over 85 LiF calls on 2.13.0 saved 0.19 s in one order and cost 0.05 s
in the other. These paired timings start with prepared device inputs.
Benchmark consecutive calls and the whole simulation separately.

Should you recapture an existing graph?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Suppose the first 16 frames give candidate counts from :math:`m` to
:math:`M`. Consider the simple alternative :math:`2M-m` to a capacity
of :math:`M`. If the latter is already installed, charge the full new
capture time. When choosing between two fresh deployments, charge the
difference in setup times. If you measure both plans to make the
choice, also account for the trial.

We applied this rule to 12 new EquFlashV2 OAM trajectories at 1 fs
with two initial velocities per system and size. The test included Si,
LiF and MgO, 8 and 64 atoms, PyTorch 2.5.1 and 2.13.0 on V100. These
runs used a single candidate capacity, shared read-only weights and
full energy, force and stress on prepared device graphs. We measured
185 consecutive calls per run and included all retries. The larger
capacity fit every held-out list. It recovered its setup cost against
ordinary execution in all 24 runs. After charging **both** captures,
18 of the 24 still saved time. Four runs had identical capacities.

For an existing graph only two switches recovered the cost within
185 calls. Both were the same eight-atom LiF trajectory. Increasing
capacity from 808 to 852 took the hit count from 83 to 185 and saved
2.92 and 7.61 seconds after setup. With the other initial velocities,
178 hits became 185 and the switch **cost** 6.47 and 6.86 seconds.
The 64-atom LiF trajectories gained 35 and 56 hits but neither switch
paid back. Interleaving the plans and synchronizing after every call
gave four successful switches. Test the calling pattern you expect.
These runs measure replay on recorded inputs. The FP64 trajectories
were generated separately.

Share storage across frozen captures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default each capture owns a private model. For multiple snapshots of
a **read-only** model, ``share_frozen_weights=True`` may be set on
``RadiusGraphReplay`` and ``PeriodicStressReplay``.

.. code-block:: python

   net.eval().requires_grad_(False)
   with md_inference_kernels():
       run = PeriodicStressReplay(
           net, first, edge_capacity=capacity, share_frozen_weights=True
       )

The graph keeps its own module, buffers and parameter bindings. It
borrows the storage of versioned parameters. Rebinding a parameter
leaves the old snapshot active. An ordinary in-place update invalidates
it on both hits and retries. Recapture after **any** model change.
Never write through ``.data``, external pointers or aliases with
independent version counters. Custom layers and hooks must leave these
weights untouched, including during warmup. A detected write cannot
be undone. Embeddings with ``max_norm`` renormalize their weights on
lookup and are rejected. Serialize evaluations on one CUDA stream.

With 135 frozen parameters occupying 171.25 MiB in EquFlashV2 OAM, this
saved 172.6–172.9 MiB of incremental allocated memory at peak capture
on V100. For 8-atom Si the peak dropped from about 383 to 211 MiB.
For 64-atom LiF it dropped from about 1,704 to 1,532 MiB. The check
cost 40–58 microseconds per call. Observed time ratios for private
over shared storage were 0.992–0.999. A compact model saved only
0.25 MiB. These are separate fixed-graph measurements on both stacks
in both orders. They exclude the source model and cannot be subtracted
from a different benchmark's process peak.

Check periodic forces and stress in ASE
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For ASE, start with a single energy model in evaluation mode and a
fully periodic ``Atoms`` object. Set ``neighbor_list_type="cutoff"`` on
``ASECalculator`` or ``get_calculator``. Choose a radius in the model's
length units that covers the Core and every pair energy. For example,
a dispersion layer can extend beyond the message passing cutoff.

.. code-block:: python

   eager = calc.with_stress()
   atoms.calc = eager
   sigma = atoms.get_stress()
   energy = atoms.get_potential_energy()
   forces = atoms.get_forces()

   # Choose a capacity including all candidate edges and the skin.
   atoms.calc = eager.with_force_replay(atoms, edge_capacity=capacity)
   replayed = atoms.get_stress()
   print(atoms.calc.force_replay_counts)

The first query computes all three quantities at one geometry. ASE
returns energy in eV, forces in eV/Å and stress in eV/Å³, positive
for tension, in ``xx, yy, zz, yz, xz, xy`` order. The shear entries
average the transposed components. Changing only the cell invalidates
the cache and updates the Cartesian image shifts. The CUDA snapshot
uses ordinary evaluation on its frozen weights if the current list
exceeds capacity. Counts refer to graph replays and eager retries.
A cache hit adds neither, and the kernel setting alone does not
establish which individual kernels ran.

The copy exposes only these three quantities. Use the original calculator
for auxiliary outputs. The stress path accepts atomic reference energies,
unit conversion and total energy normalization in simulation mode.
It excludes Q/S priors and delta transforms. Ordinary evaluations
pass through charge and multiplicity. A model consuming these fields
cannot use this masked replay.

The same interface is available in the end-to-end timer. For a
potential whose longest pair radius is 6 in model length units, try

.. code-block:: bash

   enerzyme benchmark-ase model_dir periodic.extxyz --device cuda --dtype float32 \
     --stress --neighbor-list cutoff --cutoff 6 --json
   enerzyme benchmark-ase model_dir periodic.extxyz --device cuda --dtype float32 \
     --stress --neighbor-list cutoff --cutoff 6 --replay-edges 1024 --json

Replace 1024 with a measured capacity for these frames. Use the same
skin in both runs. The timer forces each evaluation even on identical
frames, loads the trajectory before timing, and checks every warmup
frame. With replay, read ``max_abs_stress_eV_per_angstrom3`` alongside
the energy and force differences. Timed hit and miss counts exclude
warmup. The reported peak covers all live allocations in the process.

Train at fixed composition
--------------------------

For a supervised minibatch with :math:`B` structures and :math:`N` total
atoms, ``ForceLossReplay`` differentiates

.. math::

   L=\frac{\lambda}{B}\sum_b(E_b-y_b)^2+
     \frac{1}{3N}\sum_{i,k}(F_{ik}-f_{ik})^2,
   \qquad F_{ik}=-\frac{\partial E}{\partial R_{ik}}.

The captured work includes the mixed derivatives with respect to
coordinates and parameters. Use targets in the model's training units.
The scalar weight :math:`\lambda` must be positive. Keep species, counts
``N`` and contiguous ``batch_seg`` fixed across steps and ensure pairs
stay within structures. The labels have shapes ``[B]`` and ``[N, 3]``.

.. code-block:: python

   import torch
   from enerzyme.models.mp.replay import ForceLossReplay

   step = ForceLossReplay(net.train(), first, edge_capacity=capacity, energy_weight=0.2)
   optimizer = torch.optim.AdamW(step.model.parameters(), lr=0.0015)
   for batch, y, f in batches:
       loss, energy, forces = step(batch["Ra"], batch["idx_i"], batch["idx_j"],
                                   y, f, batch.get("offsets"))
       torch.nn.utils.clip_grad_norm_(step.model.parameters(), 10., error_if_nonfinite=True)
       optimizer.step()
   torch.save(step.model.state_dict(), "trained.pt")

**Use the parameters of ``step.model``.** The step owns a trainable copy.
Each call replaces its gradients. The returned tensors are detached and
the optimizer runs outside the recording. Use ordinary training for other
objectives, accumulation, dropout, running statistics, changing
compositions or AMP. Update parameter values in place. Recapture after
changing the model structure, tensor storage or constant buffers.
Rebinding a tied weight also requires recapture even when the list
from ``parameters()`` stays unchanged. The graph would still read the
old address. For validation use ``step.model.eval()`` normally and
restore training mode before the next step.

``ForceLossReplay`` also accepts ``active_capacity`` together with
``edge_capacity``. Size both for the **entire batch**. Compare the
gradient of every optimized parameter after a missed step and a
subsequent hit, including parameters with no gradient.

If all steps have the same candidate count, omit both capacities
to record the original graph with a fixed cutoff mask. This can
handle an edge energy readout or another model without a padded
receiver plan. Continue passing the current endpoints and offsets.
The current mask must agree at every index. A changed length or mask
executes the ordinary model for that call. Inspect ``step.hits`` and
``step.misses``. A later matching call can use the recording again.

A same-weight check should cover the loss, all trainable gradients and
a parameter update. Floating-point reduction order can then lead two
long runs to different checkpoints. Compare held-out errors over multiple
seeds and include repeated ordinary training as a control.

On three training seeds of MD17 aspirin the median wall time for 3,000
EquFlashV2 updates changed from 175.53 to 40.45 s on a V100. Median
peak allocation increased from 194 to 211 MiB. The corresponding times
for the two custom exchange recipes were 15.75 to 6.78 s and 18.26 to
7.15 s. For a separate trained checkpoint, independent 200 fs NVE
runs gave 21.88 and 3.54 ms per FP32 force evaluation including the
integrator. See the `training and MD controls <https://github.com/Benzoin96485/Enerzyme/blob/devel/scripts/uno_real_contacts.md>`_
for the repeats, held-out errors and trajectory comparisons.

:ref:`Compare paired training runs <assessment-training-repeats>` on the
two-hop example for a worked comparison of channel products, replay and
their combined effect on time, memory and held-out errors.

How edge order changes the cost of a reduction
-----------------------------------------------

For a private gather, channel product and receiver sum, compare
``channels_last`` and ``segmented`` on the same inputs. The latter
:doc:`groups adjacent writes <../models/recipe_irreps>`. It can make
good use of a list grouped by receiver. It also works when a replay
gets a different ordering on the next step.

.. code-block:: python

   from enerzyme.models.mp.nn.md_kernels import channel_product_kernels
   from enerzyme.models.mp.replay import PeriodicStressReplay

   with md_inference_kernels(), channel_product_kernels("segmented") as counts:
       run = PeriodicStressReplay(net.eval(), first)
       print(counts["segmented"])
       energy, forces, stress = run(Ra, idx_i, idx_j, offsets, cell)

For example, on 64-atom periodic Si, LiF and MgO, we captured a trained
EquFlashV2 OAM step on receiver-ordered pairs. We then reused it with
the same rows randomly permuted, including their image shifts.
The table reports the median across the three crystals of the ratio
of ``channels_last`` to ``segmented`` median CUDA event times. Each
ordering used 14 alternating trials after three warmups on a V100.

.. list-table::
   :header-rows: 1

   * - PyTorch
     - Receiver order
     - Shuffled
   * - 2.5.1
     - 1.063×
     - 1.020×
   * - 2.13.0
     - 1.093×
     - 1.017×

On the 8-atom systems the ordered ratios fell to 1.020× and 1.026×.
Over both sizes, orders and environments, absolute differences against
the ordinary joint derivative were at most :math:`7.63\,10^{-6}` eV,
:math:`9.54\,10^{-7}` eV/Å and :math:`5.22\,10^{-8}` eV/Å³ for energy,
force components and symmetric stress. These checks use one GPU family.
On a different target remeasure the whole step with the actual
neighbor-list builder and the same reporting convention.

When the edge weights are FP64
-------------------------------

The ``segmented`` option also covers FP64 channel products with
external per-edge weights, a sender gather and a receiver reduction.
See :doc:`../models/recipe_irreps` for the formula and layout limits.
Check the dispatch count and compare against ordinary execution on
each target. On a V100 the same schedule took 7.77 ms on 21-atom
aspirin, compared with 6.02 ms for OpenEquivariance. For the same
NequIP-S model on a periodic water box with 23,558 atoms the times
were 99.67 and 112.91 ms, respectively.

When ordinary execution exceeds memory, try receiver tiles. The
segmented FP64 plan balances their sizes within the same tile count
and capacity. A very short final tile can otherwise incur more
workspace per edge. In one 20-case V100 trial this schedule completed
eight cases that exhausted memory without tiling. All twelve that fit
without tiling were faster that way. Training the force loss of
NequIP-M on the periodic box needed about 14.9 GiB of additional
device memory with 65,536-edge tiles. These timings exclude neighbor
construction.

Changing edge counts during an ordinary step
---------------------------------------------

A calibrated operator can also run on a new graph without recording
a CUDA graph. We measured two end frames of the seven-frame HcgC
sequence and used the remaining five only for validation. Each
545-atom frame supplied a directed list at 6 Å before the model's own
filter. This setup keeps edge construction outside the timer. See
:doc:`performance` for the calibration command. The command there
supplies a full list before filtering. The smaller list in this
experiment is sufficient for the five models tested here (cutoffs 4, 5 and 6 Å).

The table gives median milliseconds per step across the five unseen
inputs on a V100 (PyTorch 2.13, FP32). Each input used 12 timed steps
per route, 256 MiB workspace, five candidates, 10,000 expected calls
and fixed initialization seed 241. The training objective adds the
mean squared total energy and mean squared force components, with
zero targets. The threshold on each output and parameter derivative
was :math:`10^{-4}(1+|x_\mathrm{ref}|)`. The comparison excludes
calibration and optimizer updates.

.. list-table::
   :header-rows: 1

   * - Model
     - Frozen, plain → scheduled
     - Training, plain → scheduled
   * - ``weighted_paths.yaml``
     - 7.15 → 4.87
     - declined
   * - NequIP
     - 20.22 → 16.15
     - 54.35 → 40.51
   * - MACE
     - 15.99 → 13.93
     - 44.03 → 36.67
   * - BOTNet
     - 14.69 → 10.79
     - 39.99 → 27.70
   * - EquFlashV2
     - 19.80 → 14.95
     - declined

Of 25 frozen cases, six used an exact measurement after the model
cutoff and 19 used the measured interval. All passed. The three
admitted training schedules passed all 15 cases. In the two declined
runs the reference itself exceeded the gradient limit on four of five
and five of five holdout frames respectively. A speedup measured in
frozen mode gives no evidence about the stability of force training.

We repeated the experiment on the same GPU model with PyTorch 2.5.1
and CUDA 12.4. The earlier run used PyTorch 2.13 and CUDA 12.6. Triton,
cuDNN and e3nn versions also changed. All five candidate decisions
checked with the old profile returned ``target mismatch``. After fresh
calibration the same five frozen and three training schedules passed
all their held-out cases. The V100 training medians for NequIP, MACE
and BOTNet were 51.64 → 40.38, 40.51 → 34.13 and 39.25 → 27.35 ms
respectively. This checks two software environments on one GPU family.

For FP64 we checked the same **procedure** on two installations of
NequIP-S, NequIP-M and MACE. Each used nine model and input pairs
in both frozen and force-training mode with 32 MiB of workspace.
Two additional NequIP-M runs on HcgC allowed 128 MiB. Each run
calibrated two poses, saved the profile, reloaded it and evaluated
four unseen poses. The measured intervals were 10 to 22 edges wide.

.. list-table:: New FP64 poses on the same V100 family
   :header-rows: 1

   * - PyTorch
     - Accepted intervals
     - Hits strictly inside
     - Hits at a measured count
     - Hits outside
     - Interior hits paying back in 1,000 calls
   * - 2.13.0
     - 15/20
     - 24/32
     - 21/28
     - 0/20
     - 14/24
   * - 2.5.1
     - 11/20
     - 17/32
     - 18/28
     - 0/20
     - 12/17

All 240 poses including the calibration inputs passed the numerical
checks. Each strictly interior hit beat the ordinary recipe in both
execution orders. The last column charges calibration, installing
the saved plan and the first call. It projects subsequent calls at
that workload. Actual trajectories visit multiple sizes. Measure
the distribution of hits and the cost of fallbacks on those inputs
before choosing a policy.

.. _channel-holdout:

Testing channel products on unseen inputs
-------------------------------------------

We used the :ref:`two-hop example <short-channel-products>`, a named
Allegro and its standalone recipe. We also checked two forms of the
same three-block EquFlashV2 with 64 channels and maximum degree one.
For each model we calibrated a separate FP32 policy with
``algebra=True`` on the smallest and largest candidate lists at 5 Å.
The HcgC lists ranged from 19,772 to 19,790 edges. On CPU we used
21-atom aspirin on one Xeon Platinum 8260 thread. Both sets used seed 71,
at most five candidates, 12 calibration
steps and a 10,000-call horizon. Force training used

.. math::

   L = (E/N)^2 + \frac{1}{3N} \sum_{i,\alpha} F_{i\alpha}^2.

Each cell below gives two median speedups against the compiled recipe
with scheduling off, first for frozen energy and forces and then with
the loss backward pass. We took the ratio of ten-step medians on each
of five other inputs, then the median across those inputs.

.. list-table::
   :header-rows: 1

   * - Fixed model
     - CPU 2.13
     - V100 2.5.1
     - V100 2.13
   * - Two-hop example
     - 1.17× / 1.15×
     - 1.29× / 1.36×
     - 1.29× / 1.35×
   * - Allegro
     - 1.09× / 1.16×
     - 1.90× / 2.08×
     - 1.86× / 1.92×
   * - Standalone pair recipe
     - 1.24× / 1.21×
     - 2.00× / 2.14×
     - 1.91× / 1.92×
   * - Bilinear gate
     - 0.98× / 1.05×
     - 1.08× / 1.14×
     - 1.14× / 1.21×
   * - Symmetric contraction
     - 1.05× / 1.10×
     - 1.14× / 1.21×
     - 1.22× / 1.31×

All 150 held-out comparisons passed the output and applicable gradient
checks. The first three rows used the short direct schedule on CUDA
and analytic PyTorch operations on CPU. The last two rows used other
channel schedules on CUDA. For frozen bilinear gates on CPU, no
candidate ran on the holdouts. Dispatch and timing variation still
contributed to the measured cost. Times include the remaining layers. They
exclude the setup, optimizer and neighbor builder. These tests measure
the compiler's choices within each model. The CPU and GPU inputs differ.

A pair model keeps state per edge. A local map on that state cannot use
a time selected by atom count. Whole channel programs and rewrites
local to edge rows may interpolate between two verified counts when
the number of atoms is unchanged and
the remaining workload and execution settings match. No extrapolation
is allowed.

Test the schedule at the chosen precision
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We repeated the comparison with the supervised force loss on the
:ref:`fresh MD17 batches <precision-new-batches>`. We fixed one fit per
model (seed 2027), using the accelerated fit of the two-hop example.
For each target and precision we timed 12 steps at each end of the
2,362–2,430 edge range in the calibration set, allowed 32 MiB of
workspace and assumed 3,000 calls. After 32 veto batches we checked
128 more. Each number below is the median of 128 ratios of plain to
scheduled step time, including fallbacks. Each time is a median over
five steps. The two numbers in each cell use, respectively,

* one FP64 interval from distance through the last interaction with
  FP32 parameters, checked against full FP64 at :math:`10^{-4}`
* full FP64, checked against ordinary FP64 at :math:`10^{-8}`.

.. list-table::
   :header-rows: 1

   * - Fixed fit
     - Xeon 8260, 2.13
     - V100, 2.5.1
     - V100, 2.13
   * - Two-hop coupling
     - 1.18× / 1.16×
     - 1.14× / 1.16×
     - 1.25× / 1.16×
   * - Five weighted paths
     - 1.00× / 1.00×
     - 1.14× / 1.15×
     - 1.25× / 1.27×
   * - Tapered attention
     - 1.00× / 1.00×
     - 1.00× / 1.00×
     - 1.00× / 1.00×

All 2,304 batch comparisons passed. Both schedules for the two-hop
model ran on all 110 in-range batches and fell back on 18. For the
five-path coupling only GPU schedules ran. Requiring an exact edge
count had limited them to one batch. With one interval, PyTorch 2.5.1
selected a factored coupling and 2.13 a projected coupling. The latter
reduced median step time from 19.23 to 15.40 ms. Full FP64 with
scheduling took 14.16 ms. No attention rewrite ran on any test batch.

These results apply to fixed precision choices. To test the joint
decision of automatic precision and scheduling, use ``--test-frames``
in :doc:`performance`. Report both the number of active batches and
failures even when the ordinary path runs.

.. _cpu-receiver-contraction:

Fuse a channel product and its receiver sum on CPU
--------------------------------------------------

A common convolution sends a feature :math:`X_{s(e),ua}` along edge
:math:`e`. Here :math:`s(e)` and :math:`t(e)` denote its sender and
receiver. For one coupling path, including one right channel, write
:math:`C_{abc}` for its normalized angular coefficients,
:math:`Y_{eb}` for its angular input and :math:`W_{eu}` for its
learned edge weights. The output keeps the left channel :math:`u`.

.. math::

   H_{eac} = \sum_b Y_{eb} C_{abc},\qquad
   Z_{iuc} = \sum_{e:t(e)=i}\sum_a W_{eu} X_{s(e),ua} H_{eac}.

The ``bmm`` schedule uses :math:`(e,a)` as the inner matrix index.
In each row it multiplies :math:`(WX)^\mathsf{T} H`. This avoids
materializing a tensor with an output for every edge. The pullback
recomputes :math:`WX`. Given incoming gradient :math:`G` it forms
:math:`HG^\mathsf{T}` for the two factors and :math:`(WX)G` for
the angular matrix. These operations can themselves be differentiated
when training on forces.

This also covers a private scalar gate after the product, as in this
replacement for the ``weights``, ``messages`` and ``pooled`` lines in
``enerzyme/config/recipes/weighted_paths.yaml``.

.. code-block:: yaml

   - [messages, irreps_tp, source, filter, radial, {
       out: [0e, 1o, 2e],
       paths: [[1, 1, 2], [0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]]
     }]
   - [gated, irreps_scale, messages, window]
   - [pooled, sum_receiver, gated]

If :math:`s_e` is one even scalar for the entire edge, bilinearity gives

.. math::

   \sum_{e:t(e)=i} s_e\,\mathrm{TP}(X_{s(e)},Y_e;W_e)
   =\sum_{e:t(e)=i}\mathrm{TP}(X_{s(e)},s_e Y_e;W_e).

This moves a multiplication from the expanded edge channels to the
angular input. Gradients include the gate even at :math:`s_e=0`.
The product and the gated result must each have one consumer. The
gate must already be available before the product. A channel-wise
vector is not a scalar gate. A compatible CUDA schedule can use the
same identity. In either case the literal fallback multiplies after
the product. The transformed expression can round differently, so
test forces and parameter gradients on the intended target.

For a row width :math:`q`, receiver :math:`i` with degree :math:`d_i`
needs :math:`\lceil d_i/q\rceil` partial rows. The planner compares
the space for padded inputs and partial outputs with one row per atom,
keeps edge order within each receiver and sums any partial rows.
It declines if the chosen layout needs more than twice as many padded
slots as actual edges. Padding, the angular projection and partial
sums still require memory. Changed reduction order also changes
floating-point rounding.

Try the same compiler on your own weighted ``uvu`` coupling followed
by a private receiver sum. A private sender gather can join the
operation. Single edges that feed another consumer must stay available.

.. code-block:: bash

   enerzyme calibrate --recipe enerzyme/config/recipes/weighted_paths.yaml \
       --atoms 36 --mode train --device cpu --dtype float32 --algebra \
       --workspace-mib 64 --expected-calls 200 --holdout-seeds 30 33 37 \
       --repeats 5 --out cpu.json

Look for ``bmm_channel_products`` in the decisions. For a workspace
refusal, compare ``workspace_bytes`` (static) and
``backend_workspace_bytes`` (observed layout estimate) with the budget.
The guard applies at a contraction site. A refusal can occur after
earlier sites ran. Measure the process peak separately. A larger
budget can admit a timing trial even if the original path still wins.
For a direct experiment, use ``channel_product_kernels("bmm")`` and
check that ``executed == attempts > 0``. That manual choice bypasses
the timing and workspace policy.

On the five-path fit above we repeated calibration after adding this
schedule. At each of the two higher precision settings, it ran on 110
of 128 unseen batches and reverted on the other 18. With one Xeon
8260 thread and PyTorch 2.13, median plain and automatic step times
were 107.43 and 101.21 ms with a single FP64 span through the radial
layers and updates, and 97.39 and 92.64 ms in full FP64. In ordinary
FP32 no schedule qualified (80.50 and 80.95 ms). All 384 batch
comparisons passed the chosen controls. The FP32 run checked against
ordinary FP32. The two higher precision runs also used a full FP64
reference. See the
`matched comparisons <https://github.com/Benzoin96485/Enerzyme/blob/devel/scripts/benchmarks/architectures/README.md#cpu-receiver-contractions>`_
for larger systems.

Group dynamic channel products with a common right input
---------------------------------------------------------

A channel-preserving coupling (e3nn ``uuu``) can depend on a
different weight for every row and channel. Write :math:`p=(i,j,k)`
for a path from input slots :math:`i,j` to a distinct output slot
:math:`k`. For row :math:`r`, channel :math:`u`, angular indices
:math:`a,b,c`, path scale :math:`s_p` and a live coupling table
:math:`C_p` the operation is

.. math::

   Z^{(k)}_{ruc}=s_p w_{rup}\sum_{a,b}
       X^{(i)}_{rua} Y^{(j)}_{rub} C_{p,abc}.

When several paths use the same input pair, concatenate their
coefficient matrices along the output dimension. For several left
inputs sharing the same right slot, form one outer product

.. math::

   \operatorname{cat}_i X^{(i)} \otimes Y^{(j)}
     = \operatorname{cat}_i\left(X^{(i)}\otimes Y^{(j)}\right).

A block diagonal matrix maps each part to its own outputs. Apply the
row weights in instruction order and put the pieces back in output
order. This saves launches of small products at the cost of multiplying
by some zeros. Live coefficients are read on each call, including
after a checkpoint reload. Scalar and vector paths can use the
direct dot, cross or scalar product. Within a group the product has
shape ``[row, angular pair, channel]``, with contiguous channels.
The projection and both input derivatives use that same layout.

The implementation checks the range of the partial sums and the
individual factors before changing the order of multiplication.
It declines if normalizing a nonzero row weight would make it
subnormal or zero. For example, the smallest positive FP32 value
divided by :math:`\sqrt{5}` can round to zero even when multiplying
it by the projected feature first gives a normal result. A subsequent
force or weight derivative can then change by far more than one
rounding unit.

With ``--algebra``, a CPU program with these paths can try
``grouped_channel_products`` alongside ``bmm_channel_products``.
The former also packs receiver sums when present. A job with several
sites can encounter an unexpectedly expensive receiver layout late
in the step. For example, two 12-atom, 72-edge inputs can have
different maximum degrees. If any selected site refuses its live
inputs, the measured CPU plan discards partial work and reruns the
reference core with its original inputs, including any wide radial
features selected by a joined precision span. A manual
``channel_product_kernels("grouped")``
experiment keeps site-by-site fallback. Inspect ``shared_right`` as
well as the total execution count. The CUDA schedule of the same
name uses a different kernel and requires its own measurements.

Reuse the same coefficients on every row
-----------------------------------------

A different contraction is possible when the path weight depends
on the channel :math:`u` but is shared over all nodes or edges.
This happens in both a product of two spherical features and a
pair update conditioned on an environment. An ordinary program uses
a single ``sparse_cg`` or ``channel_product`` operation. No model
name or extra recipe annotation is needed.

Pack each input in channel-major order. Let :math:`I_i,J_j,K_k`
index the angular components of slots :math:`i,j,k` in the packed
axes. For each path :math:`p=(i,j,k)`, fill a disjoint block of
a zero tensor :math:`B`. Then evaluate two contractions.

.. math::

   \begin{aligned}
   B_{u,I_i(a),J_j(b),K_k(c)} &= w_{pu}\,s_p C_{p,abc},\\
   H_{rubc} &= \sum_a X_{rua} B_{uabc},\\
   Z_{ruc} &= \sum_b Y_{rub} H_{rubc}.
   \end{aligned}

Here :math:`C` is the live coupling table and :math:`s_p` its path
normalization. Analytic scalar and cross products use the corresponding
normalized coefficients. If channels also share weights, only one
copy of :math:`B` is needed. Splitting :math:`Z` restores the original
output order. Paths that overlap in all three slots, row-dependent
weights and incomplete layouts are excluded. The contractions change
the summation order. They keep gradients with respect to the path
weights, including derivatives of a force loss. Reloading weights or
tables takes effect on the next call.

For CPU execution, ``calibrate_layers(..., algebra=True)`` can measure
``packed_cg``. Test at the deployment thread count and set the
workspace limit deliberately. The intermediate :math:`H` alone has
:math:`R U D_Y D_Z` entries for :math:`R` rows and :math:`U` channels.
A rare large operand can overflow a partial projection or a sum over
rows in the weight derivative even when the original output is small.
Range checks, hooks, incompatible arithmetic and an excessive per-site
workspace estimate can all prevent execution. A refusal during measured
replay discards the partial step.

For a concrete check, we used unchanged GRACE 1L and FS recipes and
two Allegro configurations with maximum degrees two and three. With
one Xeon thread, FP32, a 1 GiB workspace ceiling and a horizon of
200 calls, calibration considered up to ten candidates. The two input
graphs for each model were the smallest and largest by edge count
among even frames 0 through 48 of an MD17 aspirin split. On frames
51, 63, 75, 87 and 99 all 40 model, mode and frame combinations
selected the packed contraction and met the component budget. The
median time ratio was 1.706× against ordinary execution and 1.265×
against selection from the other measured candidates. This comparison
used energy and forces, then the same step with a force-loss backward.
The largest observed estimate was 38.8 MiB per site, above the
default 32 MiB. Workspace estimates and process peaks measure
different quantities. See the
`Allegro release comparison <https://github.com/Benzoin96485/Enerzyme/blob/devel/scripts/benchmarks/architectures/allegro.md>`_
for timings against the independent implementation.

For a standalone GRACE program, the following runs calibration and
tests the selected profile. Provide an aspirin NPZ with at least
100 frames and separate source IDs. The two calibration indices here
are specific to the split used above. Choose the two edge counts
again when the trajectory changes.

.. code-block:: bash

   enerzyme calibrate --recipe enerzyme/config/recipe_grace.yaml \
       --dataset aspirin.npz --device cpu --mode train --dtype float32 \
       --frame 6 --edge-frame 42 --test-frames 51 63 75 87 99 \
       --expected-calls 200 --repeats 5 --algebra --max-variants 10 \
       --out packed-grace.json

.. _shared-endpoint-cg:

Project a shared environment once
----------------------------------

The :ref:`two-environment example <indexed-environments>` reads
:math:`D_j` on every outgoing edge of atom :math:`j` and :math:`D_i` on
every incoming edge of :math:`i`. The same pattern occurs in Allegro.
Let :math:`\nu(e)` choose the endpoint and :math:`B` be the packed
coefficient tensor above. The ordinary product gathers the environment
before the contraction. The CPU candidate ``indexed_cg`` changes the order.

.. math::

   \begin{aligned}
   Z_{euc}&=\sum_{a,b} X_{eua} B_{uabc} Y_{\nu(e),ub},\\
   P_{ruac}&=\sum_b B_{uabc}Y_{rub}, \qquad
   Z_{euc}=\sum_a X_{eua}P_{\nu(e),uac},\\
   \bar{P}_{ruac}&=\sum_{e:\nu(e)=r}X_{eua}\bar{Z}_{euc}.
   \end{aligned}

A bar denotes an incoming derivative. The projection can now be shared
across many edges. The backward sum still couples all of them. When
:math:`c` has width one, gather each projected vector and take a dot
product. Otherwise the planner groups edges, splits long rows if useful,
and restores the original order after batched matrix products. Each
split row gets its own projection. At most twice as many slots as real
edges are allowed. The workspace check includes the projected bank,
padding, index maps and backward storage.

The compiler needs a private right-hand gather and coefficients shared
across edges. A gather on both sides of a self-product is still used
twice. It must remain available. Edge-dependent weights, unsupported
layouts and a failed range check retain ordinary execution. In
particular, the adjoint of the bank for a local squared loss can form
:math:`\sum_e 2 Z_{euc}X_{eua}Y_{\nu(e),ub}` before applying a zero
coefficient. A finite forward result can hide overflow here. The guard
checks this local scale. An external loss can supply larger derivatives.

Use ``--algebra`` and inspect ``choices`` on new frames. A single
measurement matches the exact degree histogram, edge count, ordering
class and matrix plan at every site. With ``--edge-frame`` the compiler
may also use the **open interval** between two independently confirmed
edge counts. Both endpoints and the current graph must agree on matrix
row count, width, splitting, ordering and use of the unpadded branch.
The range transfer requires all participating blocks to use the same
edge count. It never extrapolates. A different degree histogram at
the same endpoint count cannot borrow that endpoint's time.
Inspect ``source_edges`` and the selected operation together. Other
candidates such as ``packed_cg`` can transfer on the very same input.

On CPU, two-point calibration with **frozen weights in evaluation mode**
tries to share a matrix shape across nearby degrees. Only an already
padded layout changes. Write :math:`n` for its width, or its row count
if a long row was split into fixed-width blocks. Round it to

.. math::

   q = 2^{\max(0,\lfloor\log_2 n\rfloor-3)},\qquad
   n' = q\,\lceil n/q\rceil .

This retains four significant binary digits. The extra slots are less
than one eighth of the original padded capacity. Keep the original
shape if rounding would exceed :math:`2E` slots for :math:`E` edges.
The workspace check prices the actual buffers. Zero-filled slots
never enter the neighbor list or appear in the returned edge features.
For example, two partially occupied matrices of widths 74 and 80 both
use 80 columns. A full matrix of width 74 retains its direct path.
An eligible measurement carries ``indexed_padding`` and a distinct
graph ID. Training, single-frame measurements and earlier profiles
retain the original planner.

Choose calibration frames before production
-------------------------------------------

A trajectory can visit a different range of neighbor counts once it
warms up. To fit one schedule, reserve a calibration prefix, a separate
segment for vetoes and a final set of unseen frames. A single
``--edge-frame I`` requests that exact second measurement. Pass several
indices to screen a dataset instead. For example, given an ASE trajectory
exported with positions in Å, atomic numbers and the periodic cell, and
a model with a 5 Å neighbor radius, run

.. code-block:: bash

   enerzyme calibrate --config potential.yaml --checkpoint weights.pt \
       --dataset positions.npz --graph-radius 5 --mode md --device cpu \
       --frame 0 --edge-frame 8 16 24 32 40 48 56 64 --algebra \
       --holdout 72 80 --test-frames 88 96 104 112 --expected-calls 3000 \
       --out profile.json

Use the same units, periodic flags, precision and neighbor list as in
production. The screen counts directed input edges on the nine
calibration frames, including frame 0. It keeps the first minimum and
maximum in dataset order, or just one frame for a constant count.
``edge_sample`` records every count and both selected IDs when distinct.
All sampled frames count as calibration data in overlap checks, even if
they were discarded. With ``--auto-precision`` the selected endpoints
and any explicit ``--calibration-frames`` enter the precision fit.

The input count can differ from the number of edges in a given layer.
Each site still needs its own compatible measured range and matrix
layout. Two graphs with equal counts can have different degree
distributions. Use an explicit pair if you want to test different angle
counts at the same edge count. Count fallbacks and include the cost of
screening the frames in any deployment estimate. Generating the trajectory
itself is outside the command's clock.

Does it pay for an NVE trajectory?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We tested the public Allegro OAM-S weights on periodic Si, LiF and MgO,
using ASE velocity Verlet at 1 fs with 300 K initial velocities, four
Xeon threads, FP64 geometry and FP32 model arithmetic. Each start used
3,000 force evaluations, including the initial pose. We reversed route
order on the second start. The table divides the total time without the
policy by the total with it, charging each start its own preparation,
calibration, verification, loading and warmup. Values above one saved
wall time. Frames 0–33 of an existing trajectory supplied the range,
34 and 35 could veto it, and 40, 44 and 48 tested it before deployment.

.. list-table:: Two starts per cell and PyTorch version
   :header-rows: 1

   * - Cell
     - Matrix planning
     - Selected samples out of 122
     - 2.13.0
     - 2.5.1
   * - Si, 64 atoms
     - Original
     - 122
     - 1.884
     - 1.736
   * - MgO, 64 atoms
     - Original
     - 3
     - 0.933
     - 0.945
   * - LiF, 8 atoms
     - Original
     - 85
     - 0.913
     - 0.916
   * - LiF, 8 atoms
     - Shared padded shape
     - 85
     - 1.109
     - 1.122
   * - LiF, 64 atoms
     - Original
     - 111
     - 0.923
     - 0.950
   * - LiF, 64 atoms
     - Shared padded shape
     - 111
     - 1.587
     - 1.393

The counts describe 61 sampled poses per start. We evaluated each
automatic pose again with both routes and a wide reference. Among
1,952 checks including the smaller Si and MgO cells, the maximum
component difference relative to FP64 was below :math:`7.35\times10^{-6}`
using :math:`|\Delta|/(1+|x_{64}|)`. Diverging trajectories require
separate drift checks. MgO had 3,584 edges throughout the 64-atom
calibration prefix and as many as 3,630 at the production samples. An
exact-count policy rarely applied.

For LiF, changing the matrix shape changed **which contraction ran**.
To isolate that effect from different hosts and trajectory divergence,
we replayed 44 fixed poses for both sizes on both stacks, measuring all
six orders of the plain, original and padded routes within each process.
In 173 of 176 comparisons the selected contraction changed from
``packed_cg`` to ``indexed_cg``. All 173 had a shorter median step.
Across all 44 poses the ratio of the two mean step times was 1.37–1.49
at eight atoms and 1.62–2.07 at 64. These fixed-pose timings exclude
setup. A deployment decision should use the measured trajectory totals.

What if the pilot trajectory must be generated?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We charged the planner for **165 additional evaluations** on each system.
A new trajectory supplied a count screen on poses 0–128, two veto poses
and three test poses, all before deployment. Each model then ran from two
other starts at 300 K with fresh velocities. Each start used 3,000 force
evaluations on each route. The table pools the two starts, charging
preparation **once** per route, including the plain calculator used to
generate the pilot. The hardware, step size and precision match the
preceding experiment. The counts are sampled decisions on 61 poses per
start. A sample can fall outside the calibrated range and use the ordinary
contraction. All retries contribute to the total.

.. list-table:: Ordinary time divided by planned time over 6,000 production calls
   :header-rows: 1

   * - Cell
     - Selected samples out of 122
     - 2.13.0
     - 2.5.1
   * - Si, 8 atoms
     - 122
     - 1.363
     - 1.308
   * - LiF, 8 atoms
     - 108
     - 1.327
     - 1.248
   * - MgO, 8 atoms
     - 80
     - 1.047
     - 1.033
   * - LiF, 64 atoms
     - 72
     - 1.274
     - 1.164
   * - MgO, 64 atoms
     - 51
     - 0.953
     - 0.972

At eight atoms MgO saved 15.5–17.2 s in total. Charging each 3,000-call
start the full setup cost eliminated the saving for both starts on both
stacks. At 64 atoms MgO ran faster during integration alone
(1.039–1.050), yet lost 71–88 s including setup. LiF at that size
saved 431–528 s overall, with one of two starts saving time when
charged independently. The starts and launch order varied together.

In all 1,220 sampled comparisons the maximum scaled energy or force
component difference against FP64 was below :math:`6.95\times10^{-6}`.
The largest absolute total-energy departure from the initial value on the
fresh trajectories was 0.101 meV/atom or less. These short runs do not
establish long-term stability. Budget for the number of calls for which
one plan will actually be reused.

Choose settings on the deployment target
----------------------------------------

Record processor, device, thread count, precision, software versions and
determinism. Fit the capacity on representative traces and test on fresh
ones. If setup costs :math:`T_s` and the two mean step times (including
misses) are :math:`T_e` and :math:`T_r`, a recording saves time after
:math:`n>T_s/(T_e-T_r)` steps only when :math:`T_e>T_r`. Track retained
graph memory and capture peak separately from incremental step memory.

For example, seven HcgC frames had 19,772 to 19,790 directed candidates.
On a 32 GiB V100, PaiNN averaged 9.20 ms without replay and 10.47 ms with
22,272 slots. A second run used 19,968 slots and took 8.60 ms with replay
versus 9.23 ms without. Both recordings hit every time. A hit count cannot
replace timing. These are measurements on one GPU family. See the
`benchmark protocol <https://github.com/Benzoin96485/Enerzyme/blob/devel/scripts/benchmarks/architectures/README.md>`_
for the matched upstream controls and the scope of each result.
