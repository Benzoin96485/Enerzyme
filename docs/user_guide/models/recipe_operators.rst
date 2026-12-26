Operator index
==============

Find the name in the second position of a YAML row. Select the name
for its equation or download the file to see the inputs, options,
state and schedule together. Each example is one row of that file,
with YAML aliases expanded. Input names are local to the example.

A superscript 1 marks the base instructions available in schema 1.
Use schema 2 for the extended vocabulary. Some instructions require a
specific layout, geometry provider or graph. Begin with
:doc:`recipe_tutorial` for a complete network, :doc:`recipe_language`
for the general syntax or :doc:`recipe_math` to browse by topic.

.. contents:: Jump to a letter
   :local:
   :depth: 1

A
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`abs <eq-branches>`
     - ``[contrast, abs, difference]``
     - :download:`pair_response.yaml <../../../enerzyme/config/recipes/pair_response.yaml>`
   * - :ref:`add <eq-arithmetic>` :sup:`1`
     - ``[z, add, x, p]``
     - :download:`recipe_layers_example.yaml <../../../enerzyme/config/recipe_layers_example.yaml>`
   * - :ref:`anchor_attention <eq-anchor>`
     - ``[[attn, qk, values], anchor_attention, pairs, h, bias, env, dist]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`angular_bilinear <eq-basis-path>`
     - ``[bilinear, angular_bilinear, neighbors, angular, circular, triplet_target, 8]``
     - :download:`recipe_gemnet.yaml <../../../enerzyme/config/recipe_gemnet.yaml>`
   * - :ref:`anticommutator <eq-matrix>`
     - ``[mixed, anticommutator, node, message]``
     - :download:`recipe_tensornet2.yaml <../../../enerzyme/config/recipe_tensornet2.yaml>`
   * - :ref:`asinh <eq-sigmoid>`
     - ``[compressed, asinh, scaled]``
     - :download:`coordination_attention.yaml <../../../enerzyme/config/recipes/coordination_attention.yaml>`
   * - :ref:`attention <eq-envelope>`
     - ``[alpha, attention, logits, window, eta, {normalization: softplus}]``
     - :download:`recipe_e2former_v3_flash.yaml <../../../enerzyme/config/recipe_e2former_v3_flash.yaml>`
   * - :ref:`attention_projection <eq-memory>`
     - ``[bias, attention_projection, edge]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`axial_linear <eq-rotation>` :sup:`1`
     - ``[carried, axial_linear, q_j, C]``
     - :download:`angular.yaml <../../../enerzyme/config/recipes/angular.yaml>`
   * - :ref:`axial_product <eq-sphere-path>`
     - ``[expanded, axial_product, node_position, value]``
     - :download:`recipe_e2former_v2.yaml <../../../enerzyme/config/recipe_e2former_v2.yaml>`

B
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`bank_join <eq-bank>`
     - ``[joint, bank_join, s, lift]``
     - :download:`recipe_e2former_v3_flash.yaml <../../../enerzyme/config/recipe_e2former_v3_flash.yaml>`
   * - :ref:`basis_projection <eq-basis-path>`
     - ``[central_map, basis_projection, bridge_rbf, {orders: 3, width: 4}]``
     - :download:`recipe_gemnet_q.yaml <../../../enerzyme/config/recipe_gemnet_q.yaml>`
   * - :ref:`bilinear <eq-contraction>`
     - ``[paths, bilinear, dense_sbf, source, C]``
     - :download:`recipe_dimenet.yaml <../../../enerzyme/config/recipe_dimenet.yaml>`
   * - :ref:`bond_projection <eq-memory>`
     - ``[bond_gate, bond_projection, edge]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`bounded_scale <eq-scale>`
     - ``[tempered, bounded_scale, score, {lower: 0.25, upper: 4.0, initial: 1.0}]``
     - :download:`recipe_tece.yaml <../../../enerzyme/config/recipe_tece.yaml>`

C
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`cartesian_basis <eq-density>`
     - ``[angular, cartesian_basis, bond_direction, 3]``
     - :download:`recipe_cace.yaml <../../../enerzyme/config/recipe_cace.yaml>`
   * - :ref:`cartesian_conditioned <eq-rank-channels>`
     - ``[shift, cartesian_conditioned, invariant, attributes, {width: C, bias: true}]``
     - :download:`cartesian_correlation.yaml <../../../enerzyme/config/recipes/cartesian_correlation.yaml>`
   * - :ref:`cartesian_contract <eq-rank>`
     - ``[c01, cartesian_contract, s0, d1]``
     - :download:`recipe_camp.yaml <../../../enerzyme/config/recipe_camp.yaml>`
   * - :ref:`cartesian_couple <eq-rank>`
     - ``[invariant, cartesian_couple, updated, updated, 0]``
     - :download:`cartesian_correlation.yaml <../../../enerzyme/config/recipes/cartesian_correlation.yaml>`
   * - :ref:`cartesian_dyad <eq-rank>`
     - ``[d1, cartesian_dyad, bond_vector, 1]``
     - :download:`recipe_camp.yaml <../../../enerzyme/config/recipe_camp.yaml>`
   * - :ref:`cartesian_harmonics <eq-harmonic>`
     - ``[[y1, y2], cartesian_harmonics, bond_vector, {lmax: 2, epsilon: 1.0e-07}]``
     - :download:`recipe_dpa4c.yaml <../../../enerzyme/config/recipe_dpa4c.yaml>`
   * - :ref:`cartesian_linear <eq-rank-channels>`
     - ``[delta, cartesian_linear, pooled, C]``
     - :download:`cartesian_correlation.yaml <../../../enerzyme/config/recipes/cartesian_correlation.yaml>`
   * - :ref:`cartesian_path_mix <eq-rank-channels>`
     - ``[mix0, cartesian_path_mix, atomic0, 3]``
     - :download:`recipe_camp.yaml <../../../enerzyme/config/recipe_camp.yaml>`
   * - :ref:`cartesian_powers <eq-powers>`
     - ``[powers, cartesian_powers, bond_vector, window, 2]``
     - :download:`recipe_equireann.yaml <../../../enerzyme/config/recipe_equireann.yaml>`
   * - :ref:`cartesian_project <eq-rank>`
     - ``[harmonic, cartesian_project, dyad]``
     - :download:`cartesian_correlation.yaml <../../../enerzyme/config/recipes/cartesian_correlation.yaml>`
   * - :ref:`cartesian_zeros <eq-rank>`
     - ``[zero, cartesian_zeros, x, 0]``
     - :download:`chiral_moment.yaml <../../../enerzyme/config/recipes/chiral_moment.yaml>`
   * - :ref:`channel_bias <eq-scale>`
     - ``[shift, channel_bias, x]``
     - :download:`polar_quadrature.yaml <../../../enerzyme/config/recipes/polar_quadrature.yaml>`
   * - :ref:`channel_gram <eq-gram>`
     - ``[gram1, channel_gram, aligned1]``
     - :download:`recipe_dpa4c.yaml <../../../enerzyme/config/recipe_dpa4c.yaml>`
   * - :ref:`channel_max <eq-constants>`
     - ``[bias, channel_max, alignment]``
     - :download:`alignment_attention.yaml <../../../enerzyme/config/recipes/alignment_attention.yaml>`
   * - :ref:`channel_outer <eq-contraction>`
     - ``[pair, channel_outer, left, right]``
     - :download:`recipe_cace.yaml <../../../enerzyme/config/recipe_cace.yaml>`
   * - :ref:`channel_product <eq-sphere-path>`
     - ``[s2, channel_product, tensor1, local1, [0e]]``
     - :download:`recipe_allegro.yaml <../../../enerzyme/config/recipe_allegro.yaml>`
   * - :ref:`channel_scale <eq-scale>`
     - ``[scaled, channel_scale, x]``
     - :download:`recipe_physnet.yaml <../../../enerzyme/config/recipe_physnet.yaml>`
   * - :ref:`clamp <eq-branches>`
     - ``[safe, clamp, degree, {min: 1}]``
     - :download:`degree_normalized.yaml <../../../enerzyme/config/recipes/degree_normalized.yaml>`
   * - :ref:`cloud_features <eq-cloud-angular>`
     - ``[geometry, cloud_features, overlap, radial, shells, angular]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`cloud_filters <eq-anchor>`
     - ``[[gs, gv, gq], cloud_filters, attn, qk, values, message_gate]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`cloud_moments <eq-cloud-angular>`
     - ``[[angular, moments, bi, bj, qi_u, qj_u, vj, qj], cloud_moments, pairs, vn, qn, u, t2, be]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`cloud_norm <eq-cloud-pair>`
     - ``[[h, vn, qn], cloud_norm, x, v, q]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`cloud_pairs <eq-cloud-pair>`
     - ``[[pairs, we, be, delta, r2, soft, dist, u, t2], cloud_pairs, graph, mu, r0, w, b]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`cloud_radial <eq-cloud-radius>`
     - ``[[radial, env], cloud_radial, r2]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`cloud_shape <eq-cloud-update>`
     - ``[shape, cloud_shape, x_next, vcov, q_next]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`cloud_sum <eq-cloud-update>`
     - ``[[dx, dv, dq], cloud_sum, pairs, gs, gv, gq, u, prec, vj, qj_u, bs, t2, qj]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`complex_contract <eq-phase>`
     - ``[next_quantum, complex_contract, s1, quantum, 1.0e-10]``
     - :download:`recipe_alphanet.yaml <../../../enerzyme/config/recipe_alphanet.yaml>`
   * - :ref:`concat <eq-split>` :sup:`1`
     - ``[p01, concat, p0, p1]``
     - :download:`recipe_e2former.yaml <../../../enerzyme/config/recipe_e2former.yaml>`
   * - :ref:`contract <eq-contraction>`
     - ``[w0, contract, weight, m0, {equation: 'h,hd->hd'}]``
     - :download:`order_attention.yaml <../../../enerzyme/config/recipes/order_attention.yaml>`
   * - :ref:`coordination <eq-coordination>`
     - ``[environment, coordination, degree, 12]``
     - :download:`coordination_attention.yaml <../../../enerzyme/config/recipes/coordination_attention.yaml>`
   * - :ref:`coordination_scale <eq-coordination>`
     - ``[gain, coordination_scale, degree, {reference: 12, width: C}]``
     - :download:`coordination_attention.yaml <../../../enerzyme/config/recipes/coordination_attention.yaml>`
   * - :ref:`couple <eq-cg>` :sup:`1`
     - ``[response, couple, next_q, u, 1]``
     - :download:`angular.yaml <../../../enerzyme/config/recipes/angular.yaml>`
   * - :ref:`coupled_rms <eq-tensor-scale>`
     - ``[[s, d, q], coupled_rms, x, dipole, quadrupole, 1.0e-06]``
     - :download:`recipe_facto.yaml <../../../enerzyme/config/recipe_facto.yaml>`
   * - :ref:`cross_gram <eq-gram>`
     - ``[gram_edge, cross_gram, left_edge, moment_edge]``
     - :download:`recipe_dpa3.yaml <../../../enerzyme/config/recipe_dpa3.yaml>`

D
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`degree <eq-sphere-layout>`
     - ``[f0, degree, pre, 0]``
     - :download:`recipe_e2former.yaml <../../../enerzyme/config/recipe_e2former.yaml>`
   * - :ref:`degree_bilinear <eq-degrees>`
     - ``[q0, degree_bilinear, target, 8]``
     - :download:`recipe_e2former_v3.yaml <../../../enerzyme/config/recipe_e2former_v3.yaml>`
   * - :ref:`degree_dot <eq-degrees>`
     - ``[moments, degree_dot, directional_i, harmonics]``
     - :download:`recipe_e2former_v3.yaml <../../../enerzyme/config/recipe_e2former_v3.yaml>`
   * - :ref:`degree_gate <eq-degrees>`
     - ``[gated, degree_gate, src, radial]``
     - :download:`so2_bottleneck.yaml <../../../enerzyme/config/recipes/so2_bottleneck.yaml>`
   * - :ref:`degree_mix <eq-ladder>`
     - ``[mix_quad, degree_mix, pair, {width: 5}]``
     - :download:`recipe_grace_fs.yaml <../../../enerzyme/config/recipe_grace_fs.yaml>`
   * - :ref:`degree_modulate <eq-ladder>`
     - ``[seed, degree_modulate, rbf, atoms, basis]``
     - :download:`channel_mixing.yaml <../../../enerzyme/config/recipes/channel_mixing.yaml>`
   * - :ref:`degree_projection <eq-degrees>`
     - ``[fields, degree_projection, update, {width: 2C}]``
     - :download:`polar_quadrature.yaml <../../../enerzyme/config/recipes/polar_quadrature.yaml>`
   * - :ref:`degree_rms <eq-focus>`
     - ``[update, degree_rms, post, {eps: 1.0e-05}]``
     - :download:`recipe_dpa4.yaml <../../../enerzyme/config/recipe_dpa4.yaml>`
   * - :ref:`degree_scalars <eq-ladder>`
     - ``[order2, degree_scalars, pair]``
     - :download:`recipe_grace.yaml <../../../enerzyme/config/recipe_grace.yaml>`
   * - :ref:`density_invariants <eq-invariant-density>`
     - ``[initial, density_invariants, mixed, 3]``
     - :download:`recipe_cace.yaml <../../../enerzyme/config/recipe_cace.yaml>`
   * - :ref:`density_normalize <eq-density>`
     - ``[scaled, density_normalize, update, density, {alpha: 1, beta: 1}]``
     - :download:`indexed_attention.yaml <../../../enerzyme/config/recipes/indexed_attention.yaml>`
   * - :ref:`density_product <eq-density>` :sup:`1`
     - ``[edge, density_product, radial, angular, pair]``
     - :download:`recipe_cace.yaml <../../../enerzyme/config/recipe_cace.yaml>`
   * - :ref:`descriptor_calibration <eq-probe>`
     - ``[calibrated, descriptor_calibration, raw, C]``
     - :download:`recipe_dpa4c.yaml <../../../enerzyme/config/recipe_dpa4c.yaml>`
   * - :ref:`distance_divide <eq-distance>`
     - ``[coefficients, distance_divide, modulated, neighbor_distance, 1.0e-08]``
     - :download:`recipe_e2former.yaml <../../../enerzyme/config/recipe_e2former.yaml>`
   * - :ref:`divide <eq-scale>`
     - ``[scaled, divide, score, 4]``
     - :download:`recipe_visnet_lsrm.yaml <../../../enerzyme/config/recipe_visnet_lsrm.yaml>`
   * - :ref:`divide_offset <eq-scale>`
     - ``[mean, divide_offset, numerator, denominator, 1.0e-06]``
     - :download:`recipe_alignn.yaml <../../../enerzyme/config/recipe_alignn.yaml>`
   * - :ref:`dot <eq-contraction>` :sup:`1`
     - ``[p, dot, u, u]``
     - :download:`recipe_layers_example.yaml <../../../enerzyme/config/recipe_layers_example.yaml>`
   * - :ref:`dropout <eq-dropout>`
     - ``[sampled, dropout, projected, {p: 0.15, skip_empty: true}]``
     - :download:`windowed_attention.yaml <../../../enerzyme/config/recipes/windowed_attention.yaml>`
   * - :ref:`dynamic_degree_mix <eq-order-gates>`
     - ``[mixed, dynamic_degree_mix, local, radial, {mode: degree_channel, rank: 1}]``
     - :download:`recipe_dpa4.yaml <../../../enerzyme/config/recipe_dpa4.yaml>`

E
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`edge_residual <eq-explicit-rows>`
     - ``[v1, edge_residual, v, dv]``
     - :download:`recipe_alphanet.yaml <../../../enerzyme/config/recipe_alphanet.yaml>`
   * - :ref:`edge_reverse <eq-endpoint>`
     - ``[swapped, edge_reverse, opposite]``
     - :download:`recipe_gemnet.yaml <../../../enerzyme/config/recipe_gemnet.yaml>`
   * - :ref:`equilibrate_charge <eq-field>`
     - ``[corrected, equilibrate_charge, raw, positive, total_charge]``
     - :download:`recipe_tensornet2.yaml <../../../enerzyme/config/recipe_tensornet2.yaml>`
   * - :ref:`euclidean_attention <eq-nonlocal>`
     - ``[nl, euclidean_attention, proj_q, proj_k, proj_v, {lebedev_num: 146, max_frequency: 9.42477796076938, max_length: 10.0}]``
     - :download:`recipe_efa.yaml <../../../enerzyme/config/recipe_efa.yaml>`
   * - :ref:`exp_normal <eq-distance>`
     - ``[long_rbf, exp_normal, fragment_distance, {width: 50, cutoff: 9.0, trainable: true}]``
     - :download:`recipe_visnet_lsrm.yaml <../../../enerzyme/config/recipe_visnet_lsrm.yaml>`
   * - :ref:`expert_sum <eq-element>`
     - ``[mix, expert_sum, stack, gate]``
     - :download:`recipe_spinconv.yaml <../../../enerzyme/config/recipe_spinconv.yaml>`

F
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`feature_norm <eq-normalization>`
     - ``[norm_nodes, feature_norm, updated, layer]``
     - :download:`recipe_alignn.yaml <../../../enerzyme/config/recipe_alignn.yaml>`
   * - :ref:`focus_gate <eq-focus>`
     - ``[delta1, focus_gate, value1, gate1, {focus: 1}]``
     - :download:`recipe_dpa4.yaml <../../../enerzyme/config/recipe_dpa4.yaml>`
   * - :ref:`focus_so2_linear <eq-focus>`
     - ``[linear1, focus_so2_linear, mixed, {width: 2C}]``
     - :download:`recipe_dpa4.yaml <../../../enerzyme/config/recipe_dpa4.yaml>`
   * - :ref:`focus_so3_linear <eq-focus>`
     - ``[up, focus_so3_linear, normalized, {width: 6C}]``
     - :download:`recipe_dpa4.yaml <../../../enerzyme/config/recipe_dpa4.yaml>`
   * - :ref:`fourier_basis <eq-basis-path>`
     - ``[fourier, fourier_basis, angle_radians, {order: 4, learnable: true}]``
     - :download:`recipe_chgnet.yaml <../../../enerzyme/config/recipe_chgnet.yaml>`
   * - :ref:`fragment_mean <eq-fragment>`
     - ``[pooled, fragment_mean, s]``
     - :download:`recipe_e2former_lsr.yaml <../../../enerzyme/config/recipe_e2former_lsr.yaml>`
   * - :ref:`fragment_receiver <eq-fragment>`
     - ``[query, fragment_receiver, q_proj]``
     - :download:`recipe_visnet_lsrm.yaml <../../../enerzyme/config/recipe_visnet_lsrm.yaml>`
   * - :ref:`fragment_residual <eq-fragment>`
     - ``[x_out, fragment_residual, x, dx]``
     - :download:`recipe_visnet_lsrm.yaml <../../../enerzyme/config/recipe_visnet_lsrm.yaml>`
   * - :ref:`fragment_sender <eq-fragment>`
     - ``[key, fragment_sender, k_proj]``
     - :download:`recipe_visnet_lsrm.yaml <../../../enerzyme/config/recipe_visnet_lsrm.yaml>`
   * - :ref:`frame_pair <eq-frame>`
     - ``[pair, frame_pair, vectors, edge_frame, {order: receiver_sender, normalize: true}]``
     - :download:`recipe_alphanet.yaml <../../../enerzyme/config/recipe_alphanet.yaml>`
   * - :ref:`frame_reduce <eq-frame>`
     - ``[projection, frame_reduce, environment, node_frame]``
     - :download:`frame_response.yaml <../../../enerzyme/config/recipes/frame_response.yaml>`

G
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`gated_mlp <eq-networks>`
     - ``[bond_update, gated_mlp, three_body, {widths: [C], bias: false, activate_last: true}]``
     - :download:`recipe_m3gnet.yaml <../../../enerzyme/config/recipe_m3gnet.yaml>`
   * - :ref:`gaunt_bispectrum <eq-bispectrum>`
     - ``[cubic222, gaunt_bispectrum, probe2, probe2, probe2]``
     - :download:`recipe_dpa4c.yaml <../../../enerzyme/config/recipe_dpa4c.yaml>`
   * - :ref:`gaussian_grid <eq-distance>`
     - ``[long_rbf, gaussian_grid, fragment_neighbor_distance, {width: 32, cutoff: 15.0}]``
     - :download:`recipe_e2former_lsr.yaml <../../../enerzyme/config/recipe_e2former_lsr.yaml>`
   * - :ref:`gaussian_overlap <eq-overlap>`
     - ``[[prec, si, sj, trace, overlap], gaussian_overlap, pairs, sigma, delta, u]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`gaussian_shells <eq-cloud-angular>`
     - ``[shells, gaussian_shells, moments, si, sj, trace, r2, soft]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`gelu <eq-sigmoid>`
     - ``[ha, gelu, h1]``
     - :download:`recipe_penne.yaml <../../../enerzyme/config/recipe_penne.yaml>`
   * - :ref:`graph_drop_path <eq-dropout>`
     - ``[branch, graph_drop_path, update, 0.0]``
     - :download:`coordination_attention.yaml <../../../enerzyme/config/recipes/coordination_attention.yaml>`
   * - :ref:`graph_softmax <eq-probability>`
     - ``[allocation, graph_softmax, logits]``
     - :download:`coordination_attention.yaml <../../../enerzyme/config/recipes/coordination_attention.yaml>`
   * - :ref:`group_sparse_cg <eq-ladder>`
     - ``[group_cg, group_sparse_cg, transported, scaled, 4]``
     - :download:`recipe_freecg.yaml <../../../enerzyme/config/recipe_freecg.yaml>`

H
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`harmonics <eq-harmonic>` :sup:`1`
     - ``[y2, harmonics, 2]``
     - :download:`angular.yaml <../../../enerzyme/config/recipes/angular.yaml>`
   * - :ref:`head_dot <eq-heads>`
     - ``[dot, head_dot, q, k, 4]``
     - :download:`recipe_e2former.yaml <../../../enerzyme/config/recipe_e2former.yaml>`
   * - :ref:`head_linear <eq-heads>`
     - ``[q_ev, head_linear, x, 3]``
     - :download:`recipe_efa.yaml <../../../enerzyme/config/recipe_efa.yaml>`
   * - :ref:`head_mul <eq-heads>`
     - ``[weighted, head_mul, alpha, v_j]``
     - :download:`recipe_e2former_v3.yaml <../../../enerzyme/config/recipe_e2former_v3.yaml>`
   * - :ref:`head_norm <eq-normalization>`
     - ``[alpha_norm, head_norm, alpha, 4]``
     - :download:`recipe_equiformer_v2.yaml <../../../enerzyme/config/recipe_equiformer_v2.yaml>`
   * - :ref:`head_score <eq-heads>`
     - ``[alpha_dot, head_score, alpha_act, 4]``
     - :download:`recipe_equiformer_v2.yaml <../../../enerzyme/config/recipe_equiformer_v2.yaml>`
   * - :ref:`head_split <eq-heads>`
     - ``[[content, gate, coeff], head_split, filtered, 4]``
     - :download:`recipe_et.yaml <../../../enerzyme/config/recipe_et.yaml>`

I
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`incoming <eq-incidence>` :sup:`1`
     - ``[g2, incoming, asw]``
     - :download:`recipe_dpa3.yaml <../../../enerzyme/config/recipe_dpa3.yaml>`
   * - :ref:`index_add_receiver <eq-reduce>`
     - ``[count, index_add_receiver, square]``
     - :download:`recipe_dpa4.yaml <../../../enerzyme/config/recipe_dpa4.yaml>`
   * - :ref:`intra_cloud <eq-cloud-update>`
     - ``[[x_next, v_next, q_next, vcov, shift], intra_cloud, xs, vs, qs]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`irreps_affine <eq-ir-linear>`
     - ``[up, irreps_affine, x, Cx0e]``
     - :download:`recipe_tace.yaml <../../../enerzyme/config/recipe_tace.yaml>`
   * - :ref:`irreps_batch_norm <eq-ir-norm>`
     - ``[normalized, irreps_batch_norm, pooled]``
     - :download:`moment_normalization.yaml <../../../enerzyme/config/recipes/moment_normalization.yaml>`
   * - :ref:`irreps_bilinear_split <eq-ir-gates>`
     - ``[[raw, gates, left, right], irreps_bilinear_split, mid, {out: Cx0e + Cx1o + Cx2e, copy_major: true}]``
     - :download:`recipe_equflashv2.yaml <../../../enerzyme/config/recipe_equflashv2.yaml>`
   * - :ref:`irreps_channelwise <eq-ir-path>`
     - ``[message, irreps_channelwise, src, sh, weights, {out: Cx0e, mode: uvu, merge: false}]``
     - :download:`recipe_equflashv2.yaml <../../../enerzyme/config/recipe_equflashv2.yaml>`
   * - :ref:`irreps_conditioned <eq-ir-linear>`
     - ``[skip, irreps_conditioned, features, attributes, Cx0e + Cx1o + Cx2e]``
     - :download:`recipe_tace.yaml <../../../enerzyme/config/recipe_tace.yaml>`
   * - :ref:`irreps_depthwise <eq-ir-path>`
     - ``[dw, irreps_depthwise, source, sh, weights, [0e, 1e, 2e]]``
     - :download:`recipe_equiformer.yaml <../../../enerzyme/config/recipe_equiformer.yaml>`
   * - :ref:`irreps_depthwise_shared <eq-ir-path>`
     - ``[value_dw, irreps_depthwise_shared, gated, sh, [0e, 2e]]``
     - :download:`recipe_equiformer.yaml <../../../enerzyme/config/recipe_equiformer.yaml>`
   * - :ref:`irreps_dot <eq-ir-norm>`
     - ``[correlation, irreps_dot, u, v_map]``
     - :download:`recipe_xpainn.yaml <../../../enerzyme/config/recipe_xpainn.yaml>`
   * - :ref:`irreps_embed <eq-ir-layout>`
     - ``[skip, irreps_embed, atoms, Cx0e]``
     - :download:`recipe_equflashv2.yaml <../../../enerzyme/config/recipe_equflashv2.yaml>`
   * - :ref:`irreps_fc <eq-cg>`
     - ``[skip, irreps_fc, x, attributes, Cx0e + Cx1o]``
     - :download:`recipe_mace.yaml <../../../enerzyme/config/recipe_mace.yaml>`
   * - :ref:`irreps_fc_rs <eq-cg>`
     - ``[fctp_2, irreps_fc_rs, ff_gate, attr, Cx0e]``
     - :download:`recipe_equiformer.yaml <../../../enerzyme/config/recipe_equiformer.yaml>`
   * - :ref:`irreps_gate <eq-ir-gates>`
     - ``[s, irreps_gate, total, Cx0e]``
     - :download:`recipe_nequip.yaml <../../../enerzyme/config/recipe_nequip.yaml>`
   * - :ref:`irreps_harmonics <eq-ir-layout>`
     - ``[sh, irreps_harmonics, 1]``
     - :download:`recipe_allegro.yaml <../../../enerzyme/config/recipe_allegro.yaml>`
   * - :ref:`irreps_head_mul <eq-ir-gates>`
     - ``[weighted, irreps_head_mul, prob, value]``
     - :download:`recipe_equiformer.yaml <../../../enerzyme/config/recipe_equiformer.yaml>`
   * - :ref:`irreps_layer_norm <eq-ir-norm>`
     - ``[norm_1, irreps_layer_norm, x]``
     - :download:`recipe_equiformer.yaml <../../../enerzyme/config/recipe_equiformer.yaml>`
   * - :ref:`irreps_linear <eq-ir-linear>`
     - ``[up, irreps_linear, x, Cx0e]``
     - :download:`recipe_botnet.yaml <../../../enerzyme/config/recipe_botnet.yaml>`
   * - :ref:`irreps_linear_rs <eq-ir-linear>`
     - ``[proj, irreps_linear_rs, dw, 32x0e + 16x1e + 8x2e]``
     - :download:`recipe_equiformer.yaml <../../../enerzyme/config/recipe_equiformer.yaml>`
   * - :ref:`irreps_norm <eq-ir-norm>`
     - ``[lengths, irreps_norm, local, {smoothing: 1.0e-5}]``
     - :download:`moment_normalization.yaml <../../../enerzyme/config/recipes/moment_normalization.yaml>`
   * - :ref:`irreps_pack <eq-ir-layout>`
     - ``[field, irreps_pack, s, p]``
     - :download:`species_feedback.yaml <../../../enerzyme/config/recipes/species_feedback.yaml>`
   * - :ref:`irreps_rms_norm <eq-ir-norm>`
     - ``[norm, irreps_rms_norm, x]``
     - :download:`recipe_equflashv2.yaml <../../../enerzyme/config/recipe_equflashv2.yaml>`
   * - :ref:`irreps_scale <eq-ir-gates>`
     - ``[weighted, irreps_scale, normalized, gates]``
     - :download:`moment_normalization.yaml <../../../enerzyme/config/recipes/moment_normalization.yaml>`
   * - :ref:`irreps_shifted_layer_norm <eq-ir-norm>`
     - ``[local, irreps_shifted_layer_norm, mapped, {smoothing: 1.0e-5}]``
     - :download:`moment_normalization.yaml <../../../enerzyme/config/recipes/moment_normalization.yaml>`
   * - :ref:`irreps_sigmoid_gate <eq-ir-gates>`
     - ``[gated, irreps_sigmoid_gate, value_in, 32x0e + 16x1e + 8x2e]``
     - :download:`recipe_equiformer.yaml <../../../enerzyme/config/recipe_equiformer.yaml>`
   * - :ref:`irreps_so3_harmonics <eq-ir-layout>`
     - ``[sh, irreps_so3_harmonics, 2]``
     - :download:`recipe_equiformer.yaml <../../../enerzyme/config/recipe_equiformer.yaml>`
   * - :ref:`irreps_square <eq-ir-path>`
     - ``[square, irreps_square, projected, [0e, 1o, 2e]]``
     - :download:`recipe_tace.yaml <../../../enerzyme/config/recipe_tace.yaml>`
   * - :ref:`irreps_symmetric <eq-ir-symmetric>`
     - ``[contracted, irreps_symmetric, density, attributes, {out: Cx0e + Cx1o, correlation: 2}]``
     - :download:`recipe_mace.yaml <../../../enerzyme/config/recipe_mace.yaml>`
   * - :ref:`irreps_to_sphere <eq-sphere-layout>`
     - ``[nodes, irreps_to_sphere, up]``
     - :download:`recipe_tece.yaml <../../../enerzyme/config/recipe_tece.yaml>`
   * - :ref:`irreps_tp <eq-ir-path>`
     - ``[message, irreps_tp, source, sh, weights, [0e]]``
     - :download:`recipe_nequip.yaml <../../../enerzyme/config/recipe_nequip.yaml>`
   * - :ref:`irreps_unpack <eq-ir-layout>`
     - ``[raw, irreps_unpack, mid]``
     - :download:`recipe_equflashv2.yaml <../../../enerzyme/config/recipe_equflashv2.yaml>`
   * - :ref:`irreps_uuu <eq-ir-path>`
     - ``[third, irreps_uuu, square, features, {out: [0e], width: C}]``
     - :download:`cluster_correlation.yaml <../../../enerzyme/config/recipes/cluster_correlation.yaml>`

L
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`layer_norm <eq-normalization>`
     - ``[qn, layer_norm, q1]``
     - :download:`recipe_e2former.yaml <../../../enerzyme/config/recipe_e2former.yaml>`
   * - :ref:`leaky_relu <eq-piecewise>`
     - ``[source, leaky_relu, hidden]``
     - :download:`moment_normalization.yaml <../../../enerzyme/config/recipes/moment_normalization.yaml>`
   * - :ref:`learned_scale <eq-scale>`
     - ``[edge_scaled, learned_scale, edge_down, 0.25]``
     - :download:`recipe_allscaip.yaml <../../../enerzyme/config/recipe_allscaip.yaml>`
   * - :ref:`learned_sum <eq-arithmetic>`
     - ``[ratio, learned_sum, inner, five_i, five_iii, five_ii, torsion, improper]``
     - :download:`recipe_quinnet.yaml <../../../enerzyme/config/recipe_quinnet.yaml>`
   * - :ref:`lebedev_product <eq-s2>`
     - ``[product, lebedev_product, fields, shift]``
     - :download:`polar_quadrature.yaml <../../../enerzyme/config/recipes/polar_quadrature.yaml>`
   * - :ref:`linear <eq-linear>` :sup:`1`
     - ``[s1, linear, s, C]``
     - :download:`recipe_schnet.yaml <../../../enerzyme/config/recipe_schnet.yaml>`
   * - :ref:`linear_no_bias <eq-linear>` :sup:`1`
     - ``[h, linear_no_bias, x, C]``
     - :download:`recipe_schnet.yaml <../../../enerzyme/config/recipe_schnet.yaml>`

M
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`mask_neighbors <eq-neighbors>`
     - ``[masked, mask_neighbors, activated, slot_valid]``
     - :download:`recipe_allscaip.yaml <../../../enerzyme/config/recipe_allscaip.yaml>`
   * - :ref:`matrix_pack <eq-matrix>`
     - ``[left, matrix_pack, zero, a, stf]``
     - :download:`chiral_moment.yaml <../../../enerzyme/config/recipes/chiral_moment.yaml>`
   * - :ref:`matrix_product <eq-matrix>`
     - ``[ordered, matrix_product, left, right]``
     - :download:`chiral_moment.yaml <../../../enerzyme/config/recipes/chiral_moment.yaml>`
   * - :ref:`matrix_split <eq-matrix>`
     - ``[[di, da, ds], matrix_split, mixed]``
     - :download:`recipe_tensornet.yaml <../../../enerzyme/config/recipe_tensornet.yaml>`
   * - :ref:`matrix_square <eq-matrix>`
     - ``[square, matrix_square, delta]``
     - :download:`recipe_tensornet.yaml <../../../enerzyme/config/recipe_tensornet.yaml>`
   * - :ref:`mean_receiver <eq-reduce>` :sup:`1`
     - ``[environment, mean_receiver, moment]``
     - :download:`frame_response.yaml <../../../enerzyme/config/recipes/frame_response.yaml>`
   * - :ref:`message_projection <eq-memory>`
     - ``[message_gate, message_projection, edge]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`mish <eq-sigmoid>`
     - ``[active, mish, chemical]``
     - :download:`species_feedback.yaml <../../../enerzyme/config/recipes/species_feedback.yaml>`
   * - :ref:`mix_modes <eq-probe>`
     - ``[filter, mix_modes, coefficients, profiles]``
     - :download:`radial_modes.yaml <../../../enerzyme/config/recipes/radial_modes.yaml>`
   * - :ref:`move_cloud <eq-site>`
     - ``[center, move_cloud, mu0, mu, movable, shift]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`mps_phase <eq-phase>`
     - ``[phase, mps_phase, scalar, gate, {heads: 16, hidden: 96, channels: 24, rank: 6, dropout: true}]``
     - :download:`recipe_alphanet.yaml <../../../enerzyme/config/recipe_alphanet.yaml>`
   * - :ref:`mul <eq-arithmetic>` :sup:`1`
     - ``[qk, mul, q, k]``
     - :download:`recipe_geodite.yaml <../../../enerzyme/config/recipe_geodite.yaml>`
   * - :ref:`multipole_field <eq-field>`
     - ``[field, multipole_field, source, field_operator]``
     - :download:`recipe_visnet_pima.yaml <../../../enerzyme/config/recipe_visnet_pima.yaml>`

N
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`neighbor_harmonics <eq-harmonic>`
     - ``[harmonics, neighbor_harmonics, neighbor_vector]``
     - :download:`recipe_e2former.yaml <../../../enerzyme/config/recipe_e2former.yaml>`
   * - :ref:`neighbor_receiver <eq-neighbors>`
     - ``[q, neighbor_receiver, query, neighbor_source]``
     - :download:`recipe_e2former.yaml <../../../enerzyme/config/recipe_e2former.yaml>`
   * - :ref:`neighbor_sender <eq-neighbors>`
     - ``[k, neighbor_sender, key, neighbor_source]``
     - :download:`recipe_e2former.yaml <../../../enerzyme/config/recipe_e2former.yaml>`
   * - :ref:`neighbor_softmax <eq-neighbors>`
     - ``[alpha, neighbor_softmax, logits, neighbor_mask]``
     - :download:`recipe_e2former.yaml <../../../enerzyme/config/recipe_e2former.yaml>`
   * - :ref:`neighbor_value_sum <eq-neighbor-value>` :sup:`1`
     - ``[value_sum, neighbor_value_sum, value, coefficients, neighbor_source]``
     - :download:`recipe_e2former_v2.yaml <../../../enerzyme/config/recipe_e2former_v2.yaml>`
   * - :ref:`node_sum <eq-explicit-rows>`
     - ``[e2a_sum, node_sum, e2a_scale, aux_receiver]``
     - :download:`recipe_gemnet_oc.yaml <../../../enerzyme/config/recipe_gemnet_oc.yaml>`
   * - :ref:`norm <eq-contraction>` :sup:`1`
     - ``[q, norm, quad, 1.0e-08]``
     - :download:`weighted_paths.yaml <../../../enerzyme/config/recipes/weighted_paths.yaml>`
   * - :ref:`normalize_moment <eq-probe>`
     - ``[ni, normalize_moment, di, norm]``
     - :download:`recipe_tensornet.yaml <../../../enerzyme/config/recipe_tensornet.yaml>`
   * - :ref:`normalize_receiver <eq-probability>`
     - ``[weight, normalize_receiver, window, 1.0e-08]``
     - :download:`recipe_e2former_v3.yaml <../../../enerzyme/config/recipe_e2former_v3.yaml>`
   * - :ref:`normalized_silu <eq-activation-gain>`
     - ``[encoded, normalized_silu, radial]``
     - :download:`recipe_tace.yaml <../../../enerzyme/config/recipe_tace.yaml>`
   * - :ref:`normalized_smooth_leaky_relu <eq-activation-gain>`
     - ``[activated, normalized_smooth_leaky_relu, sep_alpha]``
     - :download:`recipe_equiformer.yaml <../../../enerzyme/config/recipe_equiformer.yaml>`

O
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`ones <eq-constants>`
     - ``[attr, ones, x]``
     - :download:`recipe_equiformer.yaml <../../../enerzyme/config/recipe_equiformer.yaml>`
   * - :ref:`ones_like <eq-constants>`
     - ``[unit, ones_like, x]``
     - :download:`recipe_tece.yaml <../../../enerzyme/config/recipe_tece.yaml>`
   * - :ref:`order_contract <eq-basis-path>`
     - ``[central_dot, order_contract, central, quad_zonal]``
     - :download:`recipe_gemnet_oc.yaml <../../../enerzyme/config/recipe_gemnet_oc.yaml>`
   * - :ref:`orthonormal_probe <eq-probe>`
     - ``[probe1, orthonormal_probe, aligned1, 4]``
     - :download:`recipe_dpa4c.yaml <../../../enerzyme/config/recipe_dpa4c.yaml>`
   * - :ref:`outgoing <eq-incidence>` :sup:`1`
     - ``[g1, outgoing, asw]``
     - :download:`recipe_dpa3.yaml <../../../enerzyme/config/recipe_dpa3.yaml>`

P
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`pair_distance <eq-distance>`
     - ``[vv, pair_distance, rv, vj]``
     - :download:`recipe_penne.yaml <../../../enerzyme/config/recipe_penne.yaml>`
   * - :ref:`pair_radial_mlp <eq-element>`
     - ``[p0, pair_radial_mlp, rbf, x, source_x, [12, 8]]``
     - :download:`recipe_e2former_v3_flash.yaml <../../../enerzyme/config/recipe_e2former_v3_flash.yaml>`
   * - :ref:`path_mix <eq-sphere-path>`
     - ``[moment, path_mix, difference, C]``
     - :download:`recipe_e2former_v2.yaml <../../../enerzyme/config/recipe_e2former_v2.yaml>`
   * - :ref:`performer <eq-nonlocal>`
     - ``[nl, performer, q, k, val, C]``
     - :download:`recipe_spookynet.yaml <../../../enerzyme/config/recipe_spookynet.yaml>`
   * - :ref:`polynomial_harmonics <eq-harmonic>`
     - ``[harmonics, polynomial_harmonics, direction, 2]``
     - :download:`recipe_freecg.yaml <../../../enerzyme/config/recipe_freecg.yaml>`
   * - :ref:`power_filter <eq-powers>`
     - ``[bank, power_filter, psi0, {width: 630, count: 3}]``
     - :download:`recipe_equireann.yaml <../../../enerzyme/config/recipe_equireann.yaml>`
   * - :ref:`power_mix <eq-powers>`
     - ``[mixed0, power_mix, psi0, bank, 0]``
     - :download:`recipe_equireann.yaml <../../../enerzyme/config/recipe_equireann.yaml>`
   * - :ref:`power_norm <eq-powers>`
     - ``[density0, power_norm, mixed0]``
     - :download:`recipe_equireann.yaml <../../../enerzyme/config/recipe_equireann.yaml>`
   * - :ref:`power_window <eq-window>`
     - ``[envelope, power_window, bond_length, {cutoff: 6.0, power: 2}]``
     - :download:`recipe_penne.yaml <../../../enerzyme/config/recipe_penne.yaml>`

R
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`radial_mlp <eq-networks>`
     - ``[bias, radial_mlp, rbf, [C, 4]]``
     - :download:`sparse_attention.yaml <../../../enerzyme/config/recipes/sparse_attention.yaml>`
   * - :ref:`receiver <eq-endpoint>` :sup:`1`
     - ``[vi, receiver, v]``
     - :download:`recipe_penne.yaml <../../../enerzyme/config/recipe_penne.yaml>`
   * - :ref:`rejection_inner <eq-transport>`
     - ``[dihedral, rejection_inner, dst, src, axis]``
     - :download:`recipe_freecg.yaml <../../../enerzyme/config/recipe_freecg.yaml>`
   * - :ref:`relu <eq-piecewise>`
     - ``[aligned, relu, products]``
     - :download:`moment_normalization.yaml <../../../enerzyme/config/recipes/moment_normalization.yaml>`
   * - :ref:`repeat_channels <eq-split>`
     - ``[groups, repeat_channels, source, 4]``
     - :download:`recipe_facto.yaml <../../../enerzyme/config/recipe_facto.yaml>`
   * - :ref:`replace_scalar <eq-sphere-layout>`
     - ``[ffn, replace_scalar, coeff, scalar]``
     - :download:`recipe_equiformer_v2.yaml <../../../enerzyme/config/recipe_equiformer_v2.yaml>`
   * - :ref:`residual_mlp <eq-networks>`
     - ``[q, residual_mlp, pre, {depth: 1, activation: swish, learnable: true, output_init: zero}]``
     - :download:`recipe_spookynet.yaml <../../../enerzyme/config/recipe_spookynet.yaml>`
   * - :ref:`residual_stack <eq-networks>`
     - ``[pre, residual_stack, x, {depth: 1, activation: swish, learnable: true}]``
     - :download:`recipe_spookynet.yaml <../../../enerzyme/config/recipe_spookynet.yaml>`
   * - :ref:`restore_edges <eq-memory>`
     - ``[[w_next, b_next], restore_edges, pairs, w, b, ws, bs]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`roll_channels <eq-transport>`
     - ``[shuffled, roll_channels, group_cg, 6]``
     - :download:`recipe_freecg.yaml <../../../enerzyme/config/recipe_freecg.yaml>`
   * - :ref:`rotary <eq-phase>`
     - ``[rotated, rotary, x, rope]``
     - :download:`recipe_alphanet.yaml <../../../enerzyme/config/recipe_alphanet.yaml>`
   * - :ref:`rotary_dot <eq-rotary-score>`
     - ``[score, rotary_dot, query, key, phase, {normalization: uniform}]``
     - :download:`recipe_tece.yaml <../../../enerzyme/config/recipe_tece.yaml>`
   * - :ref:`rotate <eq-rotation>`
     - ``[local, rotate, pair]``
     - :download:`recipe_equiformer_v2.yaml <../../../enerzyme/config/recipe_equiformer_v2.yaml>`
   * - :ref:`rotate_inv <eq-rotation>`
     - ``[world, rotate_inv, mixed]``
     - :download:`so2_bottleneck.yaml <../../../enerzyme/config/recipes/so2_bottleneck.yaml>`
   * - :ref:`rotate_transpose <eq-rotation>`
     - ``[geometric, rotate_transpose, zonal]``
     - :download:`recipe_dpa4.yaml <../../../enerzyme/config/recipe_dpa4.yaml>`
   * - :ref:`row_gather <eq-explicit-rows>`
     - ``[src, row_gather, x, main_sender]``
     - :download:`recipe_gemnet_oc.yaml <../../../enerzyme/config/recipe_gemnet_oc.yaml>`
   * - :ref:`row_residual <eq-explicit-rows>`
     - ``[bonds, row_residual, bond, bond_delta, angle_left]``
     - :download:`recipe_chgnet.yaml <../../../enerzyme/config/recipe_chgnet.yaml>`
   * - :ref:`row_sum <eq-explicit-rows>`
     - ``[bond_sum, row_sum, bond_filtered, angle_left, bond]``
     - :download:`recipe_chgnet.yaml <../../../enerzyme/config/recipe_chgnet.yaml>`
   * - :ref:`rsqrt_offset <eq-branches>`
     - ``[inv_v, rsqrt_offset, v2, 1.0]``
     - :download:`recipe_hyff.yaml <../../../enerzyme/config/recipe_hyff.yaml>`

S
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`s2_grid <eq-s2>`
     - ``[grid, s2_grid, up, {quadrature: lebedev}]``
     - :download:`recipe_dpa4.yaml <../../../enerzyme/config/recipe_dpa4.yaml>`
   * - :ref:`s2_project <eq-s2>`
     - ``[coeff, s2_project, g2]``
     - :download:`recipe_e2former_v3.yaml <../../../enerzyme/config/recipe_e2former_v3.yaml>`
   * - :ref:`s2_swiglu <eq-s2>`
     - ``[act, s2_swiglu, so2_linear_1, gates, [8, 8]]``
     - :download:`recipe_equiformer_v3.yaml <../../../enerzyme/config/recipe_equiformer_v3.yaml>`
   * - :ref:`scalar_memory <eq-memory>`
     - ``[[ws, edge], scalar_memory, pairs, h, we, geometry, env]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`scalar_vector_gram <eq-contraction>`
     - ``[descriptor, scalar_vector_gram, env0, env1, 8]``
     - :download:`recipe_dpa4.yaml <../../../enerzyme/config/recipe_dpa4.yaml>`
   * - :ref:`scale <eq-scale>`
     - ``[m0, scale, ii, 3]``
     - :download:`recipe_tensornet.yaml <../../../enerzyme/config/recipe_tensornet.yaml>`
   * - :ref:`scaled_activation <eq-activation-gain>`
     - ``[coefs, scaled_activation, raw_coefs, sigmoid]``
     - :download:`recipe_tece.yaml <../../../enerzyme/config/recipe_tece.yaml>`
   * - :ref:`sender <eq-endpoint>` :sup:`1`
     - ``[vj, sender, v]``
     - :download:`recipe_penne.yaml <../../../enerzyme/config/recipe_penne.yaml>`
   * - :ref:`shell_decay <eq-shell>`
     - ``[filtered, shell_decay, source, bond_length, window, 4.0]``
     - :download:`recipe_cace_ethanol.yaml <../../../enerzyme/config/recipe_cace_ethanol.yaml>`
   * - :ref:`shell_filter <eq-shell>`
     - ``[bank, shell_filter, raw, 12]``
     - :download:`recipe_cace.yaml <../../../enerzyme/config/recipe_cace.yaml>`
   * - :ref:`shell_gate <eq-shell>`
     - ``[message, shell_gate, edge, weights]``
     - :download:`recipe_cace.yaml <../../../enerzyme/config/recipe_cace.yaml>`
   * - :ref:`shell_mix <eq-shell>`
     - ``[b, shell_mix, pooled, bank]``
     - :download:`recipe_cace_ethanol.yaml <../../../enerzyme/config/recipe_cace_ethanol.yaml>`
   * - :ref:`shell_scale <eq-shell>`
     - ``[memory, shell_scale, mixed, 0.25]``
     - :download:`recipe_cace_ethanol.yaml <../../../enerzyme/config/recipe_cace_ethanol.yaml>`
   * - :ref:`shifted_softplus <eq-sigmoid>` :sup:`1`
     - ``[z, shifted_softplus, r]``
     - :download:`hybrid.yaml <../../../enerzyme/config/recipes/hybrid.yaml>`
   * - :ref:`sigmoid <eq-sigmoid>`
     - ``[gates, sigmoid, coeff]``
     - :download:`recipe_m3gnet.yaml <../../../enerzyme/config/recipe_m3gnet.yaml>`
   * - :ref:`silu <eq-sigmoid>` :sup:`1`
     - ``[qa, silu, qn]``
     - :download:`recipe_e2former.yaml <../../../enerzyme/config/recipe_e2former.yaml>`
   * - :ref:`silut <eq-piecewise>`
     - ``[filter, silut, route, 2.5]``
     - :download:`pair_response.yaml <../../../enerzyme/config/recipes/pair_response.yaml>`
   * - :ref:`sinc_attention <eq-bidirectional>`
     - ``[global_attention, sinc_attention, node_norm, slot_graph]``
     - :download:`recipe_allscaip.yaml <../../../enerzyme/config/recipe_allscaip.yaml>`
   * - :ref:`site_neighbors <eq-site>`
     - ``[[delta, r, support], site_neighbors, offset, offset, bond_vector, 4.0]``
     - :download:`mobile_sites.yaml <../../../enerzyme/config/recipes/mobile_sites.yaml>`
   * - :ref:`site_step <eq-site>`
     - ``[next_offset, site_step, offset, update, {radius: 0.5, memory: 0.5}]``
     - :download:`mobile_sites.yaml <../../../enerzyme/config/recipes/mobile_sites.yaml>`
   * - :ref:`site_vectors <eq-site>`
     - ``[[rv, nv], site_vectors, v, bond_vector]``
     - :download:`recipe_penne.yaml <../../../enerzyme/config/recipe_penne.yaml>`
   * - :ref:`slot_attention <eq-bidirectional>`
     - ``[attended, slot_attention, active, slot_graph]``
     - :download:`slot_invariants.yaml <../../../enerzyme/config/recipes/slot_invariants.yaml>`
   * - :ref:`slot_gather <eq-slots>`
     - ``[source, slot_gather, nodes, slot_graph]``
     - :download:`recipe_allscaip.yaml <../../../enerzyme/config/recipe_allscaip.yaml>`
   * - :ref:`slot_invariants <eq-bidirectional>`
     - ``[angular, slot_invariants, source, slot_graph, 4]``
     - :download:`slot_invariants.yaml <../../../enerzyme/config/recipes/slot_invariants.yaml>`
   * - :ref:`slot_join <eq-slots>`
     - ``[joined, slot_join, updated, edges]``
     - :download:`recipe_allscaip.yaml <../../../enerzyme/config/recipe_allscaip.yaml>`
   * - :ref:`slot_mean <eq-slots>`
     - ``[environment, slot_mean, attended, slot_valid]``
     - :download:`slot_invariants.yaml <../../../enerzyme/config/recipes/slot_invariants.yaml>`
   * - :ref:`slot_reverse <eq-slots>`
     - ``[reverse, slot_reverse, src, slot_graph]``
     - :download:`recipe_allscaip.yaml <../../../enerzyme/config/recipe_allscaip.yaml>`
   * - :ref:`slot_split <eq-slots>`
     - ``[[out, tail], slot_split, joined]``
     - :download:`recipe_allscaip.yaml <../../../enerzyme/config/recipe_allscaip.yaml>`
   * - :ref:`smooth_leaky_relu <eq-piecewise>`
     - ``[logits, smooth_leaky_relu, scaled]``
     - :download:`recipe_e2former.yaml <../../../enerzyme/config/recipe_e2former.yaml>`
   * - :ref:`so2_complex <eq-orders>`
     - ``[src_m1_out, so2_complex, src_m1_fc2_r, src_m1_fc2_i]``
     - :download:`recipe_escn.yaml <../../../enerzyme/config/recipe_escn.yaml>`
   * - :ref:`so2_gate <eq-order-gates>`
     - ``[gated, so2_gate, left, gates, {scalar: sigmoid, tensor: sigmoid}]``
     - :download:`recipe_tece.yaml <../../../enerzyme/config/recipe_tece.yaml>`
   * - :ref:`so2_linear <eq-orders>`
     - ``[mixed, so2_linear, local, {width: C}]``
     - :download:`order_attention.yaml <../../../enerzyme/config/recipes/order_attention.yaml>`
   * - :ref:`so2_merge <eq-orders>`
     - ``[orders, so2_merge, w0, w1, w2]``
     - :download:`order_attention.yaml <../../../enerzyme/config/recipes/order_attention.yaml>`
   * - :ref:`so2_modulate <eq-order-gates>`
     - ``[weighted, so2_modulate, local, radial]``
     - :download:`polar_quadrature.yaml <../../../enerzyme/config/recipes/polar_quadrature.yaml>`
   * - :ref:`so2_product <eq-order-gates>`
     - ``[product, so2_product, left, right, coefs, {m1m2: '>='}]``
     - :download:`recipe_tece.yaml <../../../enerzyme/config/recipe_tece.yaml>`
   * - :ref:`so2_split <eq-orders>`
     - ``[[m0, m1, m2], so2_split, mixed]``
     - :download:`order_attention.yaml <../../../enerzyme/config/recipes/order_attention.yaml>`
   * - :ref:`so2_uv <eq-orders>`
     - ``[key, so2_uv, src_local, {width: C, layout: local, weight_type: w1}]``
     - :download:`recipe_tece.yaml <../../../enerzyme/config/recipe_tece.yaml>`
   * - :ref:`so3_linear <eq-degrees>`
     - ``[up, so3_linear, pre, 8]``
     - :download:`recipe_e2former_v3_flash.yaml <../../../enerzyme/config/recipe_e2former_v3_flash.yaml>`
   * - :ref:`softmax_receiver <eq-probability>` :sup:`1`
     - ``[prob, softmax_receiver, score, {eps: 1.0e-16, detach_max: true}]``
     - :download:`recipe_equiformer.yaml <../../../enerzyme/config/recipe_equiformer.yaml>`
   * - :ref:`softplus <eq-sigmoid>`
     - ``[positive, softplus, radial]``
     - :download:`moment_normalization.yaml <../../../enerzyme/config/recipes/moment_normalization.yaml>`
   * - :ref:`sparse_cg <eq-ladder>`
     - ``[pair, sparse_cg, mix_pair, mix_pair, 4]``
     - :download:`recipe_grace.yaml <../../../enerzyme/config/recipe_grace.yaml>`
   * - :ref:`species <eq-element>`
     - ``[target, species, {endpoint: node, elements: 95, width: 32}]``
     - :download:`recipe_e2former.yaml <../../../enerzyme/config/recipe_e2former.yaml>`
   * - :ref:`species_gates <eq-element>`
     - ``[gate, species_gates, x, {domain: edge, hidden: C, experts: 8}]``
     - :download:`recipe_spinconv.yaml <../../../enerzyme/config/recipe_spinconv.yaml>`
   * - :ref:`species_linear <eq-element>`
     - ``[p, species_linear, local_p, {elements: 95, width: C}]``
     - :download:`species_feedback.yaml <../../../enerzyme/config/recipes/species_feedback.yaml>`
   * - :ref:`species_mlp <eq-element>`
     - ``[expert, species_mlp, environment, {max_Za: 83, hidden: 64, width: 96}]``
     - :download:`recipe_hyff.yaml <../../../enerzyme/config/recipe_hyff.yaml>`
   * - :ref:`species_select <eq-element>`
     - ``[raw, species_select, hydrogen, heavy, {endpoint: receiver, element: 1}]``
     - :download:`recipe_penne.yaml <../../../enerzyme/config/recipe_penne.yaml>`
   * - :ref:`sphc_gate <eq-coordinate>`
     - ``[dchi, sphc_gate, att_ev, gate]``
     - :download:`recipe_efa.yaml <../../../enerzyme/config/recipe_efa.yaml>`
   * - :ref:`sphc_invariants <eq-coordinate>`
     - ``[inv, sphc_invariants, diff]``
     - :download:`recipe_efa.yaml <../../../enerzyme/config/recipe_efa.yaml>`
   * - :ref:`sphere_gate <eq-focus>`
     - ``[gated, sphere_gate, up, activation]``
     - :download:`recipe_esen.yaml <../../../enerzyme/config/recipe_esen.yaml>`
   * - :ref:`sphere_norm <eq-focus>`
     - ``[target, sphere_norm, s, rms_norm_sh]``
     - :download:`recipe_e2former_v3.yaml <../../../enerzyme/config/recipe_e2former_v3.yaml>`
   * - :ref:`sphere_seed <eq-sphere-layout>`
     - ``[initial, sphere_seed, seed]``
     - :download:`recipe_escn.yaml <../../../enerzyme/config/recipe_escn.yaml>`
   * - :ref:`sphere_to_irreps <eq-sphere-layout>`
     - ``[features, sphere_to_irreps, s]``
     - :download:`recipe_botnet.yaml <../../../enerzyme/config/recipe_botnet.yaml>`
   * - :ref:`spin_convolution <eq-spin>`
     - ``[spin, spin_convolution, bond, spin_frame, {width: 256, group_channels: 8}]``
     - :download:`recipe_spinconv.yaml <../../../enerzyme/config/recipe_spinconv.yaml>`
   * - :ref:`split <eq-split>` :sup:`1`
     - ``[[vu, vv], split, v_mix]``
     - :download:`recipe_hyff.yaml <../../../enerzyme/config/recipe_hyff.yaml>`
   * - :ref:`split_degrees <eq-sphere-layout>`
     - ``[[dst1, dst2], split_degrees, dst]``
     - :download:`recipe_geodite.yaml <../../../enerzyme/config/recipe_geodite.yaml>`
   * - :ref:`split_widths <eq-split>`
     - ``[[dx, gate], split_widths, transformed, [C, 3]]``
     - :download:`recipe_efa.yaml <../../../enerzyme/config/recipe_efa.yaml>`
   * - :ref:`sqrt <eq-branches>`
     - ``[divisor, sqrt, safe]``
     - :download:`degree_normalized.yaml <../../../enerzyme/config/recipes/degree_normalized.yaml>`
   * - :ref:`sqrt_offset <eq-branches>`
     - ``[norms, sqrt_offset, squared, 1.0e-08]``
     - :download:`recipe_hyff.yaml <../../../enerzyme/config/recipe_hyff.yaml>`
   * - :ref:`stf_apply <eq-stf>`
     - ``[cv, stf_apply, vv, tu]``
     - :download:`recipe_hyff.yaml <../../../enerzyme/config/recipe_hyff.yaml>`
   * - :ref:`stf_matrix <eq-matrix>`
     - ``[stf, stf_matrix, empty]``
     - :download:`chiral_moment.yaml <../../../enerzyme/config/recipes/chiral_moment.yaml>`
   * - :ref:`stf_outer <eq-stf>`
     - ``[q, stf_outer, u, u]``
     - :download:`recipe_hyff.yaml <../../../enerzyme/config/recipe_hyff.yaml>`
   * - :ref:`stf_trace_cube <eq-stf>`
     - ``[cubic, stf_trace_cube, tn]``
     - :download:`recipe_hyff.yaml <../../../enerzyme/config/recipe_hyff.yaml>`
   * - :ref:`sub <eq-arithmetic>`
     - ``[excess, sub, q, core]``
     - :download:`recipe_penne.yaml <../../../enerzyme/config/recipe_penne.yaml>`
   * - :ref:`sum_fragment_edges <eq-fragment>`
     - ``[aggregate, sum_fragment_edges, message]``
     - :download:`recipe_visnet_lsrm.yaml <../../../enerzyme/config/recipe_visnet_lsrm.yaml>`
   * - :ref:`sum_neighbors <eq-neighbors>`
     - ``[degree_sum, sum_neighbors, weighted, neighbor_mask]``
     - :download:`recipe_e2former.yaml <../../../enerzyme/config/recipe_e2former.yaml>`
   * - :ref:`sum_other_receiver <eq-reduce>`
     - ``[neighbors, sum_other_receiver, message]``
     - :download:`recipe_et.yaml <../../../enerzyme/config/recipe_et.yaml>`
   * - :ref:`sum_receiver <eq-reduce>` :sup:`1`
     - ``[s, sum_receiver, m]``
     - :download:`recipe_schnet.yaml <../../../enerzyme/config/recipe_schnet.yaml>`
   * - :ref:`sum_sender <eq-reduce>` :sup:`1`
     - ``[update, sum_sender, weighted]``
     - :download:`frame_response.yaml <../../../enerzyme/config/recipes/frame_response.yaml>`
   * - :ref:`sum_triplets <eq-incidence>` :sup:`1`
     - ``[message, sum_triplets, paths]``
     - :download:`recipe_dimenet.yaml <../../../enerzyme/config/recipe_dimenet.yaml>`
   * - :ref:`switch_window <eq-window>`
     - ``[env, switch_window, bond_length, {cutoff: 3.5, width: 1.0, order: 2}]``
     - :download:`recipe_hyff.yaml <../../../enerzyme/config/recipe_hyff.yaml>`

T
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`tanh <eq-sigmoid>`
     - ``[mass, tanh, square]``
     - :download:`recipe_geodite.yaml <../../../enerzyme/config/recipe_geodite.yaml>`
   * - :ref:`tanh_channel_scale <eq-scale>`
     - ``[gain_t, tanh_channel_scale, ct, 0.0]``
     - :download:`recipe_hyff.yaml <../../../enerzyme/config/recipe_hyff.yaml>`
   * - :ref:`tempered <eq-activation-gain>`
     - ``[act1a, tempered, proj1, {kind: tanh_like, fan: 630}]``
     - :download:`recipe_equireann.yaml <../../../enerzyme/config/recipe_equireann.yaml>`
   * - :ref:`tensor_rms <eq-tensor-scale>`
     - ``[[s, t], tensor_rms, x, steerable, 1.0e-06]``
     - :download:`recipe_geodite.yaml <../../../enerzyme/config/recipe_geodite.yaml>`
   * - :ref:`transport_sum <eq-transport>` :sup:`1`
     - ``[dv, transport_sum, v, m, w]``
     - :download:`recipe_layers_example.yaml <../../../enerzyme/config/recipe_layers_example.yaml>`

U
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`unit_harmonics <eq-harmonic>`
     - ``[d_basis, unit_harmonics, 2]``
     - :download:`recipe_spookynet.yaml <../../../enerzyme/config/recipe_spookynet.yaml>`

V
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`variance_scale <eq-scale>`
     - ``[read_scale, variance_scale, read_sum]``
     - :download:`recipe_gemnet.yaml <../../../enerzyme/config/recipe_gemnet.yaml>`
   * - :ref:`vector_memory <eq-memory>`
     - ``[bs, vector_memory, be, bond_gate, env, u, bi, bj, qi_u, qj_u]``
     - :download:`recipe_tucip.yaml <../../../enerzyme/config/recipe_tucip.yaml>`
   * - :ref:`vector_norm <eq-tensor-scale>`
     - ``[vec_out_norm, vector_norm, v, {mode: max_min, trainable: false}]``
     - :download:`recipe_visnet_pima.yaml <../../../enerzyme/config/recipe_visnet_pima.yaml>`
   * - :ref:`vector_rejection <eq-transport>`
     - ``[normal, vector_rejection, vec_proj_improper1, vec_proj_improper2]``
     - :download:`recipe_quinnet.yaml <../../../enerzyme/config/recipe_quinnet.yaml>`
   * - :ref:`vector_tensor_invariants <eq-bispectrum>`
     - ``[[cubic112, quartic], vector_tensor_invariants, probe1, probe2]``
     - :download:`recipe_dpa4c.yaml <../../../enerzyme/config/recipe_dpa4c.yaml>`

W
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`weighted_channels <eq-sphere-path>`
     - ``[env0, weighted_channels, sh, w0, 32]``
     - :download:`recipe_allegro.yaml <../../../enerzyme/config/recipe_allegro.yaml>`
   * - :ref:`where_lt <eq-branches>`
     - ``[route, where_lt, score, low, high, 0.0]``
     - :download:`pair_response.yaml <../../../enerzyme/config/recipes/pair_response.yaml>`
   * - :ref:`wigner_sum <eq-wigner>`
     - ``[moment, wigner_sum, node_position, node_position, normalized, coefficients, neighbor_source, {order: 1, width: C}]``
     - :download:`recipe_e2former.yaml <../../../enerzyme/config/recipe_e2former.yaml>`
   * - :ref:`windowed_sine <eq-window>`
     - ``[modes, windowed_sine, r, {modes: 4, cutoff: 4.0}]``
     - :download:`mobile_sites.yaml <../../../enerzyme/config/recipes/mobile_sites.yaml>`

Z
-

.. list-table::
   :header-rows: 1
   :widths: 22 60 18

   * - Equation
     - Example instruction
     - Source file
   * - :ref:`zero_linear <eq-linear>`
     - ``[rotary, zero_linear, rbf, 2]``
     - :download:`recipe_tece.yaml <../../../enerzyme/config/recipe_tece.yaml>`
   * - :ref:`zero_linear_no_bias <eq-linear>`
     - ``[g, zero_linear_no_bias, rbf, C]``
     - :download:`recipe_physnet.yaml <../../../enerzyme/config/recipe_physnet.yaml>`
   * - :ref:`zonal_seed <eq-sphere-layout>`
     - ``[local, zonal_seed, gated, C]``
     - :download:`recipe_equiformer_v3.yaml <../../../enerzyme/config/recipe_equiformer_v3.yaml>`
