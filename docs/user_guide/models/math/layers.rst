From positions to energy and forces
===================================

The layer names below belong to :doc:`../layer_stack`. They surround a named
Core or a recipe. Start with distance, embedding, a radial basis, the
Core and an atomic energy readout. Add a physical energy only if the
training target and units require it.

.. _eq-layer-distance:

Make a directed graph and split ranges
--------------------------------------

With row-vector cell :math:`H` and integer image vector :math:`n`, ``DistanceLayer``
receives Cartesian offsets :math:`o=nH`. For a radius graph and a short-range
view, the geometry is

.. math::

   v_{ij}=R_j+o_{ij}-R_i,\quad r_{ij}=\sqrt{v_{ij}^{\mathsf T}v_{ij}+3\epsilon^2},\qquad
   \mathcal E_{\rm sr}=\{(j\to i)\in\mathcal E:r_{ij}<r_c\}.

The scalar regularizer :math:`\epsilon=10^{-15}` preserves the contact
length and gives zero distance gradient at contact. This replaces a fixed
offset on each Cartesian component, which could put reverse edges on
opposite sides of a strict cutoff. The blocked molecular Coulomb, D3 and
D4 paths use the same length. Floating-point rounding near the cutoff
can still change graph membership.

By default ``distance_reduction`` is ``sum_squares``. To match the
order of a three-component norm in a trained reference, set
``distance_reduction: vector_norm`` in ``build_params`` or on a
pre-Core ``Distance`` layer. A local setting takes precedence. Let
:math:`u=\lVert v\rVert_2` and
:math:`d=\lVert(v,\sqrt{3}\epsilon)\rVert_2`. The alternative computes

.. math::

   r=\begin{cases}
     d & d<10^{-6},\\
     u+3\epsilon^2/(d+u)& d\geq 10^{-6}.
   \end{cases}

Both branches equal :math:`d` because
:math:`(d-u)(d+u)=3\epsilon^2`. Above the threshold the correction is
smaller than one FP64 spacing. This keeps the order used by the
three-component reduction. Below it, the implementation substitutes
a safe nonzero vector **before** evaluating the unused :math:`u`.
Differentiating a bare norm at zero would spoil higher derivatives.
For example, with :math:`q=v/d` the gradient and Hessian of either
branch are :math:`q` and :math:`(I-qq^\mathsf T)/d`.

Changing reduction order requires fresh calibration. For a fixed-graph
comparison check that all implementations keep the same edges. Neither
arithmetic choice changes which paths are multiplied by a cutoff.

``RadiusGraphLayer`` constructs a list from the positions.
``RangeSeparationLayer`` selects the short-range rows and retains long-range
information when requested. A radius filter cannot recover a missing
image. Use a parent list covering the largest required radius. A recipe
can swap logical endpoints and reverse the displacement.

.. _eq-layer-window:

Identify the cutoff already present in a layer
----------------------------------------------

For onset :math:`a` and cutoff :math:`c`, set :math:`t=(r-a)/(c-a)`. Ordinary switches
are one below onset and zero at and above cutoff. For :math:`0<t<1`,

.. math::

   \begin{aligned}
   f_{\cos}(t)&=(1+\cos\pi t)/2,& f_{\rm squared}(t)&=f_{\cos}(t)^2,\\
   f_{\rm bump}(t)&=e^{-t^2/(1-t^2)},&
   f_{\rm smooth}(t)&=\frac{e^{-1/(1-t)}}{e^{-1/t}+e^{-1/(1-t)}} .
   \end{aligned}

``xplor`` uses :math:`s=(r^2-a^2)/(c^2-a^2)` and :math:`(1-s)^2(1+2s)` in the
switch interval.

The ``cosine_multiply_first`` option computes the interior angle as
:math:`\pi(r-a)/(c-a)`, multiplying before division. The default
``cosine`` divides first. Both return one at the onset and zero at
the cutoff, with zero first derivative at both ends. Choose the order
using the source model and validate the force loss in the target
precision. It is available as a ``cutoff_fn``, an ``EdgeEnvelope``
``kind`` or a recipe ``window_kind``.

The ``exponential`` gate uses :math:`a>0` as a smoothing
distance, evaluating :math:`\exp[-\exp(20(r-a)/a)]` below :math:`c` and zero beyond.

For polynomial envelopes define

.. math::

   U_{p,k}(x)=(1-x)^k\sum_{n=0}^{p-1}\binom{n+k-1}{k-1}x^n,\quad
   U_{p,3}=1-\frac{(p+1)(p+2)}2x^p+p(p+2)x^{p+1}
   -\frac{p(p+1)}2x^{p+2}.

``polynomial`` and ``phys`` use :math:`U_{3,3}(t)`, ``polynomial_p5`` uses :math:`U_{5,3}(t)`
and ``facto`` uses :math:`U_{6,4}(t)`. With :math:`x=r/c` inside the cutoff,
``PolynomialEnvelope`` uses :math:`U_{p,3}(x)`, the ``nequip`` cutoff has :math:`p=6`,
and ``C3CutoffEnvelope`` uses :math:`U_{p,4}(x)`.
``DimeNetEnvelope`` returns :math:`U_{p,3}(x)/x` with :math:`p` one larger than
``envelope_exponent``. Pair it with the sine basis below.

.. _eq-layer-gaussian:

Choose the distance coordinate and width
----------------------------------------

For :math:`K>1` evenly spaced centers :math:`\mu_k` on :math:`[0,c]`, :math:`\Delta=c/(K-1)`.
``GaussianRBF`` evaluates

.. math::

   B_k(r)=\exp[-\beta(r-\mu_k)^2],\qquad
   \beta=\begin{cases}
   K/c&\text{PhysNet},\\
   1/(2\Delta^2)&\text{SchNet},\\
   1/(8\Delta^2)&\text{eSEN},\\
   1/\Delta&\text{ALIGNN},\\
   1/(2s^2\Delta^2)&\text{SpinConv}.
   \end{cases}

:math:`s` is ``basis_width_scalar``. GemNet-OC uses the SchNet spacing rule on
the **unit** interval for :math:`r/c` and applies its polynomial envelope.
A separate cutoff multiplies every basis component by :math:`f(r)` when
``apply_cutoff_fn`` is enabled. When using the raw expansion, explicitly
window the edge message if it must vanish at :math:`c`.

``ExponentialGaussianRBF`` uses the same Gaussian on :math:`u=e^{-\alpha r}`
with its own centers and widths. For ``BernsteinRBF`` take :math:`u=r/c` inside
the support. For ``ExponentialBernsteinRBF`` take :math:`u=e^{-\alpha r}`.
The degree-:math:`n` Bernstein basis and the ``SincRBF`` series are

.. math::

   B_{nk}(u)=\binom nk u^{n-k}(1-u)^k,\qquad
   S_k(r)=\operatorname{sinc}((k+1)r/c),\qquad
   \operatorname{sinc}(t)=\sin(\pi t)/(\pi t).

Here :math:`n=K-1` and :math:`k` starts at zero. ``exp_weighting`` multiplies
the exponential basis by :math:`u`. For ``HybridExpSincRBF`` see
:ref:`the softened radial channels <eq-cloud-radius>`.

.. _eq-layer-bessel:

Choose a sine or spherical Bessel expansion
-------------------------------------------

With initial frequencies :math:`\omega_n=n\pi/c`, :math:`n=1,\ldots,K`,
write :math:`b_n(r)=\sin(\omega_n r)/r` and :math:`x=r/c`. The ``BesselRBF``
flavors differ in both amplitude and internal envelope.

.. math::

   \begin{aligned}
   B_n^{\rm default}&=\sqrt{2/c}\,b_n,& B_n^{\rm painn}&=b_n,&
   B_n^{\rm equflash}&=(2/c)b_n,\\
   B_n^{\rm dimenet}&=U_{p,3}(x)\sin(n\pi x)/x,&
   B_n^{\rm nequip}&=(2/c)U_{p,3}(x)b_n,&
   B_n^{\rm gemnet}&=\sqrt{2/c}\,U_{p,3}(x)b_n .
   \end{aligned}

The eSEN form uses :math:`\sqrt{2/c^3}\,U_{5,3}(x)\sin(n\pi x)/x`.
These expressions describe the positive-distance basis before any
external window. At :math:`r=0` the analytic limit of :math:`b_n` is :math:`\omega_n`.
The PaiNN flavor sets that entry to zero. EquFlash uses the scaled
limit. The default quotient assumes nonzero distances.

``SphericalBesselRBF`` uses the positive roots :math:`z_{\ell n}` of
the spherical Bessel function :math:`j_\ell`.

.. math::

   R_{\ell n}(r)=\frac{\sqrt{2}\,j_\ell(z_{\ell n}r/c)}
   {c^{3/2}|j_{\ell+1}(z_{\ell n})|}.

This produces ``max_l`` times ``num_rbf`` channels. M3GNet applies a
separate three-body cutoff.

.. _eq-layer-embedding:

Turn species, charge and spin into initial features
---------------------------------------------------

With species vocabulary index :math:`\iota(Z)`, ``OneHotAtomEmbedding``,
``RandomAtomEmbedding`` and ``NuclearEmbedding`` give respectively

.. math::

   x_{ic}=\delta_{c,\iota(Z_i)},\qquad x_i=E_{Z_i},\qquad
   x_i=E_{Z_i}+W\,\operatorname{config}(Z_i).

The electron-configuration term is optional. ``ScalarDenseEmbedding``
acts as :math:`\phi(Ws_i+b)` on a supplied scalar. ``GatherAtomEmbedding``
sums :math:`K` embedding fields, optionally dividing by :math:`\sqrt K`.

For ``ElectronicEmbedding`` let :math:`e` encode positive and negative charge
parts or absolute spin. With :math:`k=W_k(e/\max(e,1))`, :math:`v=W_v e` and
:math:`q_i=L_q(x_i)`, compute

.. math::

   a_i=\operatorname{softplus}(q_i^\top k/\sqrt d),\qquad
   u_i=\frac{a_i v}{\epsilon+\sum_{j\in G}a_j},\qquad
   y_i=\operatorname{ResidualMLP}(u_i).

``ChargeSpinEmbedding`` uses a species query and sign-selected key and
value vectors. For molecular attribute :math:`\psi_G` it scales the value by
:math:`\psi_G`, normalizes over atoms including repeated species and returns
:math:`u_i+\operatorname{MLP}(u_i)`.

.. _eq-layer-heads:

Read out and calibrate an atomic property
-----------------------------------------

``SimpleReadout`` takes the invariant part :math:`h_i` of the Core output.
A linear head, a two-layer head and a gated head have forms

.. math::

   p_i=W h_i+b,\qquad
   p_i=L_2(\phi(L_1 h_i)),\qquad
   p_i=F(h_i)\odot\sigma(G(h_i)).

Stack more hidden maps for ``mlp`` or compose residual updates for a
residual head. An attention readout first computes the weighted
neighbor sum in :doc:`attention`. ``HirshfeldReadout`` predicts the ratio
:math:`h_i^{\rm vol}=|b_{Z_i}+q_{Z_i}^\top L(h_i)/\sqrt d|`.
``AtomicAffine`` can apply :math:`s_Z(p+b_Z)` or :math:`s_Z p+b_Z`.
The orders differ whenever :math:`s_Z\ne1` and :math:`b_Z\ne0`.

.. _eq-layer-charge:

Enforce total charge and compute a dipole
-----------------------------------------

``ChargeConservation`` stores the uncorrected total and distributes a
uniform correction. ``AtomicCharge2Dipole`` then sums position moments.

.. math::

   Q_G^{\rm raw}=\sum_{i\in G}q_i,\qquad
   q'_i=q_i+\frac{Q_G-Q_G^{\rm raw}}{|G|},\qquad
   \mu_G=\sum_{i\in G}q'_i R_i .

The default target is zero. ``SpinConservation`` applies the same
correction to the spin channels. For a charged molecule a translation by :math:`t`
changes the dipole by :math:`Q_G t`. For nonuniform weights see
:ref:`equilibrate_charge <eq-field>`.

.. _eq-layer-energy:

Add electrostatic and screened repulsive energies
-------------------------------------------------

For a complete directed list count each pair with a factor of one half.
The untruncated shielded and Gaussian Coulomb kernels are

.. math::

   E_{\rm ele}=\frac{k_e}{2\epsilon_r}\sum_{ij}q_iq_j K(r_{ij}),\qquad
   K_{\rm shield}=\frac{f(r)}{\sqrt{r^2+1}}+\frac{1-f(r)}r,\qquad
   K_{\rm G}=\frac{\operatorname{erf}(r/\sigma)}r .

PhysNet blends over :math:`[0,c/2]`, SpookyNet over :math:`[c/4,3c/4]`.
SO3LR uses :math:`K_{\rm G}`, with :math:`K_{\rm G}(0)=2/(\sigma\sqrt\pi)`.
A force-shifted branch uses :math:`K(r)-K(R)-(r-R)K'(R)` below long-range
cutoff :math:`R`. The chosen flavor determines the switch and any shifts.

``WeightedCoulombEnergy`` averages *products* of charges over channels.
The normalized weights :math:`\lambda_c` sum to one after repeating each
stage weight across its channels. For the all-to-all path the sum runs
over unordered pairs in each molecule,

.. math::

   E=k_e\sum_{i<j} D(r_{ij})K(r_{ij})
   \sum_c\lambda_c q_{ic}q_{jc},\qquad
   D(r)=-\operatorname{expm1}\left(-\frac{t}{1-t}\right),\quad
   t=\min(r/r_d,1-10^{-6})^2.

The directed path assigns half the pair contribution to each receiver.
In vacuum :math:`K(r)=1/r` above the distance floor :math:`10^{-12}`.
For :math:`10^{-12}\ll r\ll r_d`, :math:`D(r)/r\simeq r/r_d^2`.
Using ``expm1`` preserves the leading term at small arguments.
With reaction field, solvent permittivity :math:`\epsilon` and cutoff
:math:`R`, pairs with :math:`r<R` use

.. math::

   K(r)=\frac{1}{\max(r,10^{-12})}
      +\frac{(\epsilon-1)r^2}{(2\epsilon+1)R^3}
      -\frac{3\epsilon}{(2\epsilon+1)R}.

For :math:`R>10^{-12}` the kernel vanishes at :math:`R` and has
left derivative :math:`-3/[(2\epsilon+1)R^2]`. A hard pair cutoff
can therefore leave a force jump.

``ZBLRepulsionEnergy`` screens the nuclear repulsion with normalized
exponential coefficients and the supplied short-range window.

.. math::

   E_{\rm ZBL}=\frac{k_e}{2}\sum_{ij}
   \frac{Z_iZ_j f_{ij}}{r_{ij}}\sum_k c_k e^{-b_k r_{ij}/a_{ij}},
   \qquad a_{ij}^{-1}=s(Z_i^p+Z_j^p),\qquad \sum_k c_k=1 .

An extra ``switch_off`` multiplies :math:`f_{ij}` by a second switch.

``StandardZBLRepulsionEnergy`` with ``flavor: lammps_metal`` uses the
same pair sum with :math:`k_e=14.399645` eV·Å, :math:`s=1/0.46850` Å⁻¹,
:math:`p=0.23`, and fixed coefficients

.. math::

   c=(0.02817,0.28022,0.50986,0.18175),\qquad
   b=(0.20162,0.40290,0.94229,3.19980).

For positive distances below ``cutoff_sr`` :math:`R`, the
:ref:`polynomial window <eq-layer-window>` is
:math:`f_{ij}=U_{m,3}(r_{ij}/R)` with :math:`m` set by ``envelope_p``.
It vanishes at and beyond :math:`R`.

.. _eq-layer-ewald:

Sum periodic electrostatics
---------------------------

For volume :math:`V`, splitting parameter :math:`\alpha`, reciprocal vectors :math:`k`
and structure factor :math:`S(k)=\sum_j q_j e^{\mathrm i k\cdot R_j}`,
``EwaldElectrostaticEnergy`` uses the conducting-boundary sum

.. math::

   \begin{aligned}
   \frac{\epsilon_r E}{k_e}
   &=\frac12\sum_{ij,n}'q_iq_j\frac{\operatorname{erfc}(\alpha r_{ijn})}{r_{ijn}}
   +\frac{2\pi}{V}\sum_{k\ne0}\frac{e^{-|k|^2/(4\alpha^2)}}{|k|^2}|S(k)|^2\\
   &\quad-\frac{\alpha}{\sqrt\pi}\sum_i q_i^2
   -\frac{\pi}{2V\alpha^2}\left(\sum_i q_i\right)^2 .
   \end{aligned}

The prime excludes the zero-image self pair. The final two terms
subtract the self interaction and include the uniform background.
Real and reciprocal cutoffs truncate the sums. Conjugate modes have
equal squared magnitude, so evaluating one representative with
multiplicity two leaves the sum unchanged.

.. _eq-layer-dispersion:

Account for dispersion
----------------------

For ``GrimmeD3Energy`` and ``GrimmeD4Energy``, the untruncated two-body
terms with Becke–Johnson damping take the form

.. math::

   E_{\rm disp}=-\frac12\sum_{ij}\sum_{n=6,8}
   \frac{s_n C_{n,ij}}{r_{ij}^n+(a_1R_{ij}^0+a_2)^n},
   \qquad C_{8,ij}=(R_{ij}^0)^2 C_{6,ij}.

D3 interpolates the reference coefficients from coordination numbers.
D4 also uses charge-dependent weights. The selected cutoff modifies the
pair kernel. Use the layer's unit conversion for the tabulated constants.

For D3 let :math:`n_i` be the coordination number and :math:`A_{ij}`
the allowed pairs of reference environments. Each pair has two centers
:math:`c_{ab},d_{ab}` and a tabulated coefficient :math:`T_{ab}` for
the two species. The normalized interpolation is

.. math::

   \ell_{ab} &= -4\left[(n_i-c_{ab})^2+(n_j-d_{ab})^2\right],\\
   C_{6,ij} &= \frac{\sum_{(a,b)\in A_{ij}}\exp(\ell_{ab})T_{ab}}
                        {\sum_{(a,b)\in A_{ij}}\exp(\ell_{ab})}.

If the valid grid is a Cartesian product and the centers depend only on
their own atom and index, the softmax separates into two atomic factors.
For example, :math:`w_{ia}=\operatorname{softmax}_a[-4(n_i-c_a)^2]`.
When the table is trainable, equal initial centers can receive independent
gradients. The layer keeps the pair interpolation in that case.

For D4 let :math:`a,b` label atomic reference environments and
:math:`s=\operatorname{softplus}(\theta)` with parameter
``_scaleq``. The normalized coordination weights :math:`g_{ia}`
come from sums of Gaussians. A reference charge :math:`q^0_{ia}`,
predicted charge :math:`q_i` and effective nuclear charge :math:`Z_i^*`
give the interpolation weights

.. math::

   u_i &= Z_i^* + q_i,\qquad v_{ia} = Z_i^* + s q^0_{ia},\\
   \zeta_{ia} &= g_{ia}
       \begin{cases}
          \exp\left(g_a\left[1-\exp(\gamma_i g_c(1-v_{ia}/u_i))\right]\right)
               & u_i > 10^{-8},\\
          \exp(g_a) & \text{otherwise}.
       \end{cases}

Write :math:`A_{Za,k}(s)` for the corrected reference polarizability
at frequency :math:`k` and :math:`w_k` for its quadrature weight.
The table and the pair coefficient are

.. math::

   T_{Za,Z'b}(s) &= \frac{3}{\pi}\sum_{k=1}^{23}
                        w_k A_{Za,k}(s) A_{Z'b,k}(s),\\
   C_{6,ij} &= \sum_{a,b}\zeta_{ia}\,
         \operatorname{stopgrad}(T_{Z_i a,Z_j b}(s))\,\zeta_{jb}.

The layer forms the symmetric weighted Gram matrix in FP64 on CPU and
CUDA and stores it in the reference data type. Loading a checkpoint or
changing the scale or reference data invalidates this derived table.
Following SpookyNet, the gradient with respect to :math:`\theta` flows
through the explicit charge weights. A finite difference that rebuilds
the table also measures its dependence on the scale. It therefore
answers a different question. Coordinate and cell derivatives at a
fixed scale use the same table.

``max_Za`` is inclusive. D4 supports atomic numbers through 86. The
old table length 87 is accepted for compatibility. When loading an
older checkpoint with a complete set of tables missing the last row,
the loader appends the corresponding original reference row.

.. _eq-physical-pair-scores:

D3 on a separable grid and D4 both reduce to a dot product. Set
:math:`w_i` to the atomic weights, using :math:`\zeta_i` for D4.
Precompute the row for each receiver :math:`i` and partner species
:math:`s`. Then

.. math::

   Q_{isb}=\sum_a w_{ia}T_{Z_i a,sb},\qquad
   K_{jb}=w_{jb},\qquad C_{6,ij}=Q_{i,Z_j,:}K_j^\top.

Weighted Coulomb uses the same operation with one group,
:math:`Q_{ic}=\lambda_c q_{ic}` and :math:`K_{jc}=q_{jc}`.
Distances and damping still depend on the actual edges.

For many pairs, one may form matrices :math:`Q_{:,s,:}K_{J_s}^\top`,
where :math:`J_s=\{j:Z_j=s\}`. Their combined width is the atom count.
Reading the original edge addresses from these blocks keeps directed
edges, repeated images and their order. In the reverse pass, each
cotangent adds to its matrix entry. With the resulting sparse matrix
:math:`G_s` the two contributions are :math:`G_sK_{J_s}` and
:math:`G_s^\top Q_{:,s,:}`. Their summation order differs from a direct
edge reduction. See :ref:`measured-pair-scores` for the numerical checks.

``TSQDODispersionEnergy`` scales free-atom polarizability and dispersion by
the positive volume ratio :math:`h_i`, then mixes pairs.

.. math::

   \alpha_i=h_i\alpha_i^0,\qquad C_i=h_i^2 C_i^0,\qquad
   C_{6,ij}=\frac{2C_iC_j\alpha_i\alpha_j}{\alpha_i^2 C_j+\alpha_j^2 C_i}.

With :math:`\bar\alpha=(\alpha_i+\alpha_j)/2` and the fitted range parameter
:math:`\gamma(\bar\alpha)`, in atomic units,

.. math::

   C_8=5C_6/\gamma,\qquad C_{10}=245C_6/(8\gamma^2),\qquad
   V_{ij}=-\sum_{n=6,8,10}\frac{C_n}{r^n+p^n},\quad
   p=5.08\,s_\gamma\bar\alpha^{1/7}.

.. _eq-layer-drude:

Relax polarizable sites
-----------------------

For ``DrudeEnergy`` let :math:`K` be the number of sites, :math:`q` the site charge,
:math:`\alpha` the atomic polarizability and :math:`v` the permanent offsets.
For a nonzero charge, the field :math:`F` at the displaced sites defines
the fixed point and nonlinear spring energy

.. math::

   a=\frac{\alpha F(v+\delta)}{Kq},\qquad
   \delta_s=\frac{a_s}{\sqrt{1+\|a_s\|^2}},\qquad
   E_{\rm spring}=\frac{Kq^2}{\alpha}\sum_s(1-\sqrt{1-\|\delta_s\|^2}).

Zero-charge sites have zero response. The polarization energy is the
relaxed electrostatic plus spring energy minus the unrelaxed
electrostatic energy. At equilibrium, differentiating the stationarity
condition for total energy :math:`U` gives

.. math::

   \frac{d\delta^*}{d\theta}
   =-(\partial_{\delta\delta}^2 U)^{-1}
   \partial_{\delta\theta}^2 U .

The ``local_spring`` adjoint approximates this inverse with independent
spring blocks. ``frozen`` omits the response, changing the mixed derivative
used in a force loss. See :doc:`../recipe_states` for convergence settings.

.. _eq-layer-force:

Reduce energies, differentiate and estimate spread
--------------------------------------------------

``EnergyReduce`` adds the atomic contributions and pools by molecule.
``Force`` takes the negative coordinate gradient for each output head.

.. math::

   E_G=\sum_{i\in G}\left(E_i^{\rm learned}+\sum_a E_i^{(a)}\right),\qquad
   F_i=-\nabla_{R_i}E_G,\qquad
   \frac{\partial F_i}{\partial\theta}=-\frac{\partial^2 E_G}
   {\partial\theta\,\partial R_i}.

The last expression explains why training on forces tests second
derivatives. When a stress is requested, the strain derivative is
:math:`V^{-1}\partial E/\partial\varepsilon` for a homogeneous deformation of
positions and cell under the tensile-positive convention. Keep the
neighbor and mode lists fixed when checking this derivative locally.

For :math:`K` predictions along the ensemble axis, ``ShallowEnsembleReduce``
can return the mean, unbiased sample variance and its square root.

.. math::

   \bar y=\frac1K\sum_k y_k,\qquad
   s^2=\frac1{K-1}\sum_k(y_k-\bar y)^2,\qquad s=\sqrt{s^2}.

The optional centering step subtracts the mean over the first axis
from each member before computing the spread.
