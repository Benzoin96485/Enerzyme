Distance-dependent angular resolution
=====================================

A short edge can carry high angular degrees while a distant edge retains
the scalar and dipole channels. The graph cutoff, embedding, node updates
and readout stay in place. This changes the learned energy function.
The compiler **only** applies RAL when you set ``ral.enabled: true``.
Optimization, edge fusion, calibration and loading an ordinary checkpoint
leave it off. Use ``ral: false``, ``ral: {enabled: false}`` or omit the field
to keep the original model.

The examples under ``example/compiler/ral/`` are small Modelhub pipelines.
The radii and penalty scales are starting points for experiments. Inspect
each plan from the repository root with

.. code-block:: console

   python -m enerzyme.models.mp.recipe example/compiler/ral/esen.yaml
   python -m enerzyme.models.mp.recipe example/compiler/ral/nequip.yaml
   python -m enerzyme.models.mp.recipe example/compiler/ral/equflashv2.yaml

For a named model use ``block_backend: recipe``. This minimal example uses
the degree-two eSEN preset and a fixed transition from 2 to 4 Å.

.. code-block:: yaml

   architecture: esen
   build_params:
     block_backend: recipe
     ral:
       enabled: true
       mode: gated
       radii: [4.0]
       widths: [2.0]

For a schema 2 recipe put the same ``ral`` mapping at the top level or pass
it to ``build_recipe(spec, ral=options)``. Specify it in one place only.
The pass runs on checked edge messages before the optimizer produces
alternative execution plans.

Supported messages
------------------

* **eSEN** requires the degree-wise gate between two SO(2) maps. The compiler
  gates local features after rotation, after each map and before rotating
  back. The optional ``reflection_symmetric: true`` keeps only the real
  matrix of each nonzero order and shares it between the signed components.
  This changes parameter shapes. Keep the setting fixed across checkpoints.
  Grid activations that mix degrees are unsupported.
* **NequIP** and **EquFlashV2** use externally weighted tensor products.
  Enerzyme assigns each path the maximum of the input, harmonic and output
  degrees. The corresponding scalar gate multiplies its radial weights.
  An expert of degree :math:`k` includes paths with all three degrees at
  most :math:`k` and preserves their original normalization. This is Enerzyme's choice of
  tensor-product extension. NequIP's default ``l_max: 1`` has no higher
  degrees to gate. Explicitly select ``l_max: 2`` or higher, or a compatible
  preset such as L or XL.
* The EquFlashV2 example sets ``copy_major: true`` in both ``nonlinear_kwargs``
  and ``ff_nonlinear_kwargs`` to keep whole irreducible representations
  together. The legacy bilinear gate layout can make the energy depend
  on the orientation. RAL preserves the selected layout. Use the same
  layout for the baseline and the variant when comparing them.

Learning radii
--------------

In ``mode: gated`` each entry in ``radii`` corresponds to one degree from
2 through the model limit. Use the same units as the graph cutoff. Set
``learnable: true`` to train each block's radii independently. By default
they are fixed buffers. The compiler checks the initial radii against
the graph cutoff. The widths default to the smaller of 2 and the initial
radius for each degree.

At distance :math:`r` the gate is :math:`6t^5 - 15t^4 + 10t^3` with
``t = clamp((R - r) / w, 0, 1)``. Its first two derivatives vanish at
both ends. The gated model still evaluates the full angular operators.

The learnable model exposes ``ral_gates`` with one row per edge and one
column per gated degree, averaged over scheduled messages. Optionally add
``ral_penalty`` to the Modelhub loss as in the eSEN example. It averages
over edges and sums the result with one weight per degree. The overall
``weight`` defaults to 1. With a positive ``warmup_steps`` the trainer ramps
the penalty linearly from zero to full strength using the global step.
To freeze the learned radii rebuild with ``learnable: false``, load the same
state dictionary with ``strict=True`` and remove the penalty.

Switching to fixed bands
------------------------

``mode: bands`` blends shared-weight experts with a smooth partition of unity.
For ``experts: [1, 2, 4]`` the two boundaries are the mean radii of degrees 2
and 3. A transition ends at each boundary and spans ``transition_width``
(default 0.15). Boundaries must decrease with non-overlapping windows.
The following code takes a trained named eSEN model and its Modelhub entry.

.. code-block:: python

   from enerzyme.models.ff import build_model
   from enerzyme.models.mp.recipe import band_options, transfer_ral_weights

   options = band_options(trained, experts=[1, 2, 4])
   params = dict(entry["build_params"], ral=options)
   bands = build_model(entry["architecture"], entry.get("layers"), params)
   transfer_ral_weights(trained, bands)

Save the new options alongside the checkpoint. The helper copies the
backbone and retains the target's routing buffers. Train or fine-tune
again through the band model and omit ``ral_penalty``. The smooth mixture
can change both energies and forces. You can also supply fixed radii
directly as in the NequIP and EquFlashV2 examples.

Eager execution groups the selected edges and evaluates compact operators.
``sparse: false`` or capture by ``torch.compile`` uses a full-width masked
mixture for static shapes. Profile on the target hardware and validate
force errors, especially for distant noncovalent contacts. Shared radial
networks and geometry preparation still have their original widths.

See Khangeldin, Ignacz and Ghanem,
`Distance-Dependent Angular Resolution for Equivariant Interatomic Potentials
<https://arxiv.org/abs/2612.19902>`_, sections 3.2–3.4.
