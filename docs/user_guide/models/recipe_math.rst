How to read the equations
=========================

Start with the six rows in :doc:`recipe_tutorial`. Use :doc:`recipe_operators`
when you know an instruction's name. Read by topic below to choose
which operation belongs in your model.

One row, several axes
---------------------

* :math:`i` is the receiver, :math:`j` the sender, :math:`e=(j\to i)` a directed
  edge and :math:`G` a molecule. A sum over :math:`j\to i` counts each edge,
  including distinct periodic images of the same atom.
* :math:`x_{ic}` is a scalar channel, :math:`v_{iac}` has Cartesian component
  :math:`a`, and :math:`X_{i\ell mc}` has degree :math:`\ell` and component
  :math:`-\ell\le m\le\ell`. A letter omitted from both sides, such as
  the atom index in :math:`y=Wx+b`, is carried unchanged.
* :math:`[x,y]` concatenates channels, :math:`\odot` multiplies corresponding
  entries, :math:`\otimes` forms an outer product and :math:`\langle\cdot\rangle`
  denotes an average over the indicated axes. :math:`W,b` are learned
  parameters unless a fixed map is specified. A small :math:`\epsilon` guards
  a division or root. Its placement matters near zero.

As a check, start with :math:`v` of shape :math:`[N,3,C]`. A channel projection
:math:`y_{iad}=\sum_c W_{dc}v_{iac}` changes the width to :math:`D` and keeps
the three coordinates. The contraction :math:`\sum_a y_{iad}y_{iad}` removes
those coordinates, giving :math:`[N,D]` scalars. Summing over neighbors
changes the **row domain** instead. Use :doc:`recipe_language` to check the
domain as well as the shape.

Equations by topic
------------------

.. toctree::
   :maxdepth: 1

   math/scalar
   math/graph
   math/geometry
   math/attention
   math/tensors
   math/moments
   math/irreps
   math/sphere
   math/cloud
   math/layers
