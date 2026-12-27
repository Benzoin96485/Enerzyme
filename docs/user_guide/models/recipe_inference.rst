Frozen weights with fixed or changing neighbors
================================================

For ordinary training and evaluation, start with the named layers or
your usual recipe. These optional snapshots trade setup and storage for
repeated execution. A batch supplied to ``freeze_recipe`` fixes the
preferred edge order. Omitting the batch prepares each new order at
call time on supported programs. Both paths use a private, read-only
copy. Load a different checkpoint into the original network, then
freeze again. An in-place edit can leave a packed table stale.

An e3nn block may have both an FX graph and a scripted implementation.
The snapshot can copy their existing programs and bind private tensors
without regenerating the code. Remove instrumentation before freezing.
Recompile an edited FX graph before using it. If the graph and script
disagree, rebuild the original model from its definition and load the
intended weights before making a snapshot. The copy checks reject
changes that would disappear or become active during copying.

.. _recipe-fixed-graph:

Reusing a neighbor graph for force inference
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If the same atoms stay within the cutoff over many evaluations, the
compiler can reuse their sparse indices and pack frozen weights once.
Start with a standalone recipe or a named model with recipe blocks.
Load the checkpoint and select the device and precision before freezing.
This example computes energy and conservative forces on CUDA.

.. code-block:: python

   import torch
   from enerzyme.models.ff import build_model
   from enerzyme.models.mp.recipe import freeze_recipe

   model = build_model("visnet", build_params={"block_backend": "recipe"},
                       verbose=0).cuda().eval()
   i, j = torch.where(~torch.eye(4, device="cuda", dtype=torch.bool))
   batch = dict(Ra=torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                                 [0., 0., 1.]], device="cuda", requires_grad=True),
                Za=torch.tensor([6, 1, 1, 1], device="cuda"),
                idx_i=i, idx_j=j, N=[4], batch_seg=torch.zeros_like(i[:4]))
   snapshot = freeze_recipe(model, batch, triton=True)
   print(snapshot.blocks[0].fn.fixed_ops)
   out = snapshot(dict(batch))
   print(out["E"], out["Fa"])

The snapshot owns a copy of the weights. Rebuild it after a checkpoint,
device or precision change. Keep gradients enabled for coordinates.
The default ``triton=False`` uses PyTorch and also runs on CPU. The
Triton path targets FP32 CUDA inference with a single coordinate
derivative. Use the ordinary model for training with a force loss.

The ``fixed_ops`` list shows what the compiler selected for each block.

* ``parallel_linear`` packs independent projections of the same tensor.
  For example, moving a value projection after the score calculation
  still lets it share a matrix multiply with the query and key.
* ``filtered_head_dot`` reads the two node banks and a channel filter
  directly. ET and ViSNet both use this form. The unfiltered
  ``head_dot`` and ``weighted_sum`` also apply to the standalone
  :download:`sparse attention example <../../../enerzyme/config/recipes/sparse_attention.yaml>`.
* ``cubic`` combines two channelwise tensor products of a common
  input and reuses their Jacobian for forces. See :ref:`recipe-cubic`.
* ``residual_cubic`` keeps the quadratic intermediate as an output
  contribution when a second product uses it and the original input.
* ``symmetric_cubic`` uses the same derivative for a mixture of first,
  second and third powers with a live scalar condition.
* ``sum`` reduces incoming edge values. The sparse index handles
  unsorted receivers without changing the order of the edge features.

The sparse calls compare the live endpoints with the saved indices.
A changed cutoff list uses the original sparse math for that call.
The optimized path becomes available again when the endpoints and
their order match. Checking fresh CUDA indices can synchronize the
device. The snapshot skips the layer calibration plan and raises an
error if no block exposes compatible operations. The default named
model keeps its usual execution plan.

Time both paths with the same weights and positions. The benchmark
checks energy and forces against the native model and reports extra
peak CUDA allocation above resident weights and caches.

.. code-block:: bash

   python -m scripts.benchmarks.compiler.bench_recipe_binding visnet --device cuda --sizes 216 \
       --fixed triton --warmup 3 --repeats 20

Two V100 trials in :file:`test/fixtures/validation/fixed_recipe.json`
compared a frozen recipe with its optimized copy. Each trial used
20 alternating pairs after warmup. The ratio below is the median
of paired times, ordinary divided by optimized. A ratio below 1
means the optimized path took longer. Snapshot setup and resident
allocations are excluded.

.. list-table:: Energy and force inference with random FP32 weights
   :header-rows: 1

   * - Model
     - Atoms
     - Trial 1
     - Trial 2
     - Extra peak memory saved
   * - ET
     - 64
     - 0.964
     - 0.962
     - 10.8%
   * - ET
     - 216
     - 0.978
     - 0.967
     - 11.1%
   * - ET
     - 384
     - 1.015
     - 1.017
     - 11.2%
   * - ViSNet
     - 64
     - 1.014
     - 1.003
     - 3.1%
   * - ViSNet
     - 216
     - 1.030
     - 1.029
     - 4.0%
   * - ViSNet
     - 384
     - 1.026
     - 1.029
     - 4.0%

For training, ``explain_rewrites(model, algebra=True)`` can offer
``parallel_linear`` separately on live matrix projections. Calibrate
that candidate on your own batch using :ref:`recipe-bound-search`.
This version reads the current weights on every call and preserves
which branches receive a gradient.


.. _recipe-cubic:

Reuse a cubic Jacobian for forces
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In the :download:`cluster correlation example <../../../enerzyme/config/recipes/cluster_correlation.yaml>`,
one channel of ``features`` supplies all three factors in
:math:`y=Q(P(x,x),x)`. Let :math:`P_{mij}` and :math:`Q_{dmk}` be
the two frozen bilinear maps, including their path normalizations and
coupling coefficients. Evaluating each map on basis vectors gives

.. math::

   T_{dijk} = \sum_m Q_{dmk}P_{mij},\qquad
   y_d = \sum_{ijk} T_{dijk} x_i x_j x_k.

The coefficient tensor need not be symmetric. Differentiation gives

.. math::

   J_{di} = \sum_{jk}
      (T_{dijk} + T_{djik} + T_{djki}) x_j x_k,\qquad
   y = Jx/3,\qquad \bar{x} = J^\mathsf{T}\bar{y}.

The factor of three follows from homogeneity. The compiler combines
equal monomials :math:`x_j x_k` and :math:`x_k x_j` and removes exact
zero rows and columns of the coefficient matrix. One matrix product
then gives the active entries of :math:`J`. An ordinary force evaluation
reuses this tensor. A differentiable backward rebuilds its dependence on
:math:`x` before taking a second derivative.

Try the snapshot from a checkout. The example uses untrained weights.

.. code-block:: python

   import torch
   from enerzyme.certification import load_model
   from enerzyme.models.mp.recipe import freeze_recipe

   model = load_model(
       "enerzyme/config/recipes/cluster_correlation.yaml",
       dtype=torch.float64, init_seed=105,
   ).eval()
   frozen = freeze_recipe(model)
   print(frozen.blocks[0].fn.fixed_ops)

The match depends on data flow. The first output must feed only the
second call, and all three arguments must refer to the same original
tensor. Both operators must have unweighted ``uuu`` paths, identical
channel multiplicities and traceable unmodified e3nn kernels. Dynamic
weights, other consumers and incompatible layouts keep their original
calls. This optimization targets small coefficient tables in eager
FP64 on CPU and CUDA. Prepare it before graph capture. It caps
the size of the basis probes and the per-call
Jacobian. Check ``fixed_ops`` for the plan, then measure a typical batch.

In a single-threaded test on packed pairs of 14, 48 or 160 atoms,
the ordinary-to-snapshot median paired time ratios for energy and
forces ranged from 1.26 to 1.48 after warmup. The packed constants used
14,656 bytes. Building the entire snapshot took 75 to 224 ms across
two PyTorch environments. Charging setup to 36 calls gave ratios from
0.67 to 1.12 on CPU. In the equivalent V100 test the warm ratios
ranged from 1.62 to 1.78, and ratios with setup ranged from 1.22 to
1.39. The two tests used PyTorch 2.5.1 and 2.13.0 with identical
FP64 parameters across stacks. These are measurements of a small
synthetic program. Include preparation in a short-run budget.

When the intermediate contributes to the output
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let :math:`P` and :math:`Q` be bilinear maps with frozen weights
shared across rows. In each channel a residual block can compute

.. math::

   p=P(x,x),\qquad z=(b+p)+Q(p,x).

The compiler tabulates each map by feeding in pairs of basis
vectors. One matrix multiplication per map applies all channels to a
batch of rows. With :math:`P_{mij}=P(e_i,e_j)_m` and
:math:`Q_{dmk}=Q(e_m,e_k)_d`, this gives

.. math::

   p_m=\sum_{ij}P_{mij}x_i x_j,\quad q_d=\sum_{mk}Q_{dmk}p_m x_k,
   \qquad z_d=(b_d+p_d)+q_d.

For an incoming gradient :math:`v`, ordinary differentiation gives

.. math::

   \bar b_d &= v_d,\qquad
   \bar p_m = v_m+\sum_{dk}v_d Q_{dmk} x_k,\\
   \bar x_i &= \sum_{mj}\bar p_m(P_{mij}+P_{mji})x_j
             +\sum_{dm} v_d Q_{dmi}p_m.

Keeping the two additions in order matters. In FP64 a scalar example
with :math:`b=-2^{54}, p=2^{54}, q=1` returns one. Evaluating
:math:`b+(p+q)` loses the last term. The two tables also avoid
recovering :math:`p` by dividing a cubic derivative by three before
the cancellation. Each matrix multiplication may still round its own
sum differently. Check the energy and its derivatives on your data.

The compiler checks the two calls, operands, additions and uses.
An extra consumer of :math:`p` prevents this rewrite. Explicit
channel-product schedules and edge-specific weights stay separate.

For example, use the recipe backend of the two-layer EquFlashV2
preset and put these options under ``Core.params``.

.. code-block:: yaml

   nonlinear_type: symmetric_contraction
   nonlinear_kwargs: {contraction_degree: 3}
   ff_nonlinear_type: symmetric_contraction
   ff_nonlinear_kwargs: {contraction_degree: 3}

With 32 channels and :math:`\ell_{\max}=2`, the first block reported
two ``residual_cubic`` entries. The scalar block kept its own
channel-product path. This variant uses initialized weights. The
released GGNN OAM model uses a different activation.

We compared the same FP64 weights on aspirin, the buckyball catcher
and periodic silicon. The silicon test includes stress. The other two
include energy and forces. On PyTorch 2.5.1 and 2.13.0 the warm
speedup over the ordinary recipe ranged from 1.17 to 1.43 on a
single CPU thread and 1.49 to 1.56 on a V100. The largest absolute
force difference from native was below :math:`1.25\times10^{-13}`.

The two ordered tables required 746,496 bytes. The snapshot copies
the model and its generated programs independently. Including the
median time to prepare it, the estimated break-even point was
5 to 21 calls on CPU and 15 to 17 on V100. Across 24 timed calls
the speedup including that preparation was 1.03 to 1.13 on CPU and
1.13 to 1.17 on V100. These estimates start from a constructed
model. Measure setup and execution separately for each workload.

.. _recipe-symmetric-cubic:

Share derivatives across three polynomial degrees
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a single channel at one receiver, an ``irreps_symmetric`` operation
with correlation three and a single column of attributes :math:`y` has
the form

.. math::

   f_d(x,y)=y\sum_{\nu=1}^3 \sum_{i_1,\ldots,i_\nu,p}
       U^{(\nu)}_{d,i_1,\ldots,i_\nu,p}\,b^{(\nu)}_p
       \prod_{s=1}^{\nu} x_{i_s}.

The path weights :math:`b` are frozen. The input :math:`x` and the
attribute :math:`y` can both depend on the coordinates. For example, a
sum of cutoff envelopes can supply :math:`y`. Append one unit coordinate
:math:`w=(x,1)` and multiply each term by :math:`w_{\rm last}^{3-\nu}`.
The polynomial :math:`H(w)` inside the sum is now homogeneous of degree
three. With :math:`J=\partial H/\partial w` and an output cotangent
:math:`v`, the values and pullbacks are

.. math::

   H = Jw/3,\qquad f = yH,\qquad
   \bar x = y(J^\mathsf{T}v)_{1:\dim x},\qquad \bar y=v^\mathsf{T}H.

This also holds when :math:`y=0`. The compiler links a Jacobian entry
to the pairs :math:`w_jw_k` that can contribute to it on any path.
Each connected component of this graph becomes one small dense product.
This saves space when different outputs share only some pairs.

``freeze_recipe`` prepares eligible operations in the copied FX blocks.
For a model that already owns symmetric contractions, the same preparation
is available independently of the recipe compiler. This example uses
random weights and tests a varying attribute.

.. code-block:: python

   import torch
   from enerzyme.models.mp.equivariant.body_order import SymmetricContraction
   from enerzyme.models.mp.recipe import prepare_frozen_products

   layout = "8x0e + 8x1o"
   product = SymmetricContraction(layout, layout, 3, num_elements=1)
   product.double().eval().requires_grad_(False)
   x = torch.randn(5, 8, 4, dtype=torch.float64, requires_grad=True)
   y = x[:, 0, :1]
   reference = product(x, y)
   sizes = prepare_frozen_products(product)
   print(sum(sizes.values()))
   torch.testing.assert_close(product(x, y), reference)

Call ``prepare_frozen_products`` after loading weights and moving the model
to its final device and dtype. The call **modifies the given model** and
returns a mapping from module paths to retained table sizes in bytes.
The default budget is 64 MiB across that call. Construction uses additional
temporary storage. An empty mapping means that no table was installed.
Use ``max_bytes=0`` to release the tables on that model.

As with a reassociated matrix product, different intermediates can
overflow or underflow. Preparation skips nonzero frozen factors whose
magnitudes lie outside :math:`[2^{-160},2^{160}]`. For
:math:`U b x^3 y` there are at most six factors. With inputs on this
scale the exponent of each nonzero product stays within :math:`\pm960`
before summation. Cancellation can still affect relative accuracy. Runtime
features and attributes are not scanned. For unusually scaled inputs
use the ordinary product and check the result against a reference.

The plan runs in eager FP64 on CPU and CUDA. Training, integer species
lookups, changed tensors, instrumentation and large intermediates use
the ordinary operation. Reloading a state dictionary invalidates the
affected plan. Prepare again to refresh it. Use normal versioned tensor
updates. Writes through ``.data`` or external storage bypass version
checks and can leave stale coefficients. Checkpoint keys are unchanged.
When using a frozen recipe snapshot, rebuild it from the original model
after any weight change.

A separate FP64 test of a single-column symmetric product covered
14, 48 and 160 atoms. On V100 the warm ratios were 1.18 to 1.30
relative to the ordinary model. Including the first preparation
reversed that result for 36 calls in both environments. Across two
independent runs on the older stack the estimated payback for 14
atoms varied from 24 to 395 calls. Repeat the cold measurement in
fresh processes before extrapolating a warm result.

.. _recipe-live-rows:

Reuse projections while the neighbors change
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A fixed set of projections can serve different molecules or frames.
For one edge domain, form receiver row pointers
:math:`p_0=0,\ p_{i+1}=p_i+\#\{e:i_e=i\}`. After grouping the
edges by receiver with permutation :math:`\pi`, a weighted sum is

.. math::

   h_{ic}=\sum_{k=p_i}^{p_{i+1}-1}
      a_{\pi(k),\,\mathrm{head}(c)}\, v_{j_{\pi(k)},c}.

The row pointers, permutation and endpoints belong to one evaluation.
Blocks with the same edge domain can reuse that layout. A narrower
cutoff needs its own rows. An unchanged edge count alone cannot
establish that two layouts agree. Each pending backward pass keeps
the layout it used, even if a caller refills an input index buffer.

Run this CPU example from the repository root. The two attention
steps share weights. Moving one H atom changes which pairs survive
the 5 Å cutoff. The weights are initialized for an implementation
check, so the predictions have no physical interpretation.

.. code-block:: python

   import torch
   from enerzyme.certification import load_model
   from enerzyme.models.mp.recipe import freeze_recipe

   model = load_model("enerzyme/config/recipes/sparse_attention.yaml",
                      init_seed=42, dtype=torch.float64).eval()
   frozen = freeze_recipe(model)
   z = torch.tensor([8, 1, 1])
   for length in (0.95, 5.1, 1.05):
       x = torch.tensor([[0., 0., 0.], [length, 0., 0.], [0., 0.96, 0.]],
                        dtype=torch.float64, requires_grad=True)
       i, j = torch.where(~torch.eye(len(x), dtype=torch.bool))
       frame = dict(Ra=x, Za=z, N=[3], batch_seg=torch.zeros_like(z),
                    idx_i=i, idx_j=j)
       ref, out = model(dict(frame)), frozen(dict(frame))
       for field in ("E", "Fa"):
           torch.testing.assert_close(out[field], ref[field])

This mode accepts standalone FX recipe blocks and moving-site programs
with a verified support rule. Use eager execution without autocast,
hooks or an enclosing CUDA Graph capture. Keep ``triton=False`` for
the PyTorch path. On CUDA, try ``triton=True`` with FP32 inputs and a
single force derivative. The packed projections survive across calls,
but row construction and any sorting still cost time.

Measure both options against your current reusable model. For example,
on a one-thread CPU the changing-row mode beat freezing again for every
frame of aspirin, buckyball catcher and 545-atom HcgC. It was slower
than reusing the original snapshot with ordinary sparse reductions on
changed graphs. An optional layout is useful only when the saved work
covers its construction.

Moving sites can leave and re-enter
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Using ``x`` and ``z`` from the last frame above, the same interface can
prepare a TUCIP recipe. Its input atoms and internal sites have different
index spaces. The model constructs the site pairs itself.

.. code-block:: python

   from enerzyme.models.ff import build_model

   layers = [
       dict(name="Core", params=dict(k_bond_splats=1, d_ffn=201)),
       dict(name="EnergyReduce"), dict(name="Force"),
   ]
   cloud = build_model("tucip", layers, dict(block_backend="recipe"), verbose=0).double().eval()
   live = freeze_recipe(cloud, compact=True)
   water = dict(Ra=x, Za=z, N=[3], batch_seg=torch.zeros_like(z))
   ref, out = cloud(dict(water)), live(dict(water))
   for field in ("E", "Fa"):
       torch.testing.assert_close(out[field], ref[field])

The default retains all candidate pairs. For ``compact=True`` let
:math:`I_t` select the rows inside the guarded radius at interaction
:math:`t`. For either edge memory :math:`M`, write the gather matrix
as :math:`P_t` and the updated compact rows as :math:`U_t`. Restore
the full row order before the next interaction,

.. math::

   M_{t+1} = M_t + P_t^\mathsf{T}(U_t - P_t M_t).

An omitted row keeps both its old value **and its derivative**. A later
movement may bring that row back. In a six-step check, detaching the
omitted memories left energy unchanged. The norm of the resulting
force difference reached :math:`6.01\times10^{-7}` in model units. With the
derivative retained the two FP64 paths agreed to roundoff.

A final bias after a window, a transform that mixes rows, or a radial
support wider than declared can invalidate compaction. Check both the
recipe and live modules. An ineligible program must use the full path or
the original model. On a trajectory, also compare the actual site masks
near the cutoff. Small arithmetic changes can change the selected rows
even if aggregate energy and force checks pass.

.. code-block:: bash

   python -m scripts.benchmarks.architectures.bench_tucip --atoms 24 \
       --live compact --walk-std 0.02 --repeats 6

Use ``--live full`` to time all candidate pairs. For CUDA add
``--device cuda --kernels``. The synthetic walk tests the call pattern.
Use saved physical frames and a trained checkpoint for a deployment
decision.
