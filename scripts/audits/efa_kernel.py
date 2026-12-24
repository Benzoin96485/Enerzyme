"""Two-atom test for rotational defects in scalar Euclidean attention.

Use --upstream with the official euclidean_fast_attention checkout on
PYTHONPATH in its JAX environment. Neither path needs a trained model.
One active complex pair isolates the sampled cosine at the top frequency.
"""

import argparse
import json
import math

import numpy as np


def upstream(points, omega):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import e3x
    from euclidean_fast_attention import rope

    grid, weights = e3x.so3.lebedev_quadrature(num=points)
    q = jnp.array([[math.sqrt(2.), 0.], [0., 0.]])[:, None, None]
    k = jnp.array([[0., 0.], [1., 0.]])[:, None, None]
    v = jnp.array([[0.], [1.]])[:, None, None]

    def energy(x):
        return rope.apply(q, k, v, x, jnp.array([omega]), grid, weights,
                          jnp.zeros(2, dtype=int), jnp.ones(1, dtype=bool)).sum()

    def evaluate(pos):
        value, grad = jax.value_and_grad(energy)(jnp.array(pos))
        return float(value), -np.asarray(grad)

    return evaluate


def native(points, omega):
    import torch
    from enerzyme.models.mp.equivariant.s2.lebedev import lebedev_tensors
    from enerzyme.models.mp.nonlocal_.rope import linear_efa_aggregate

    grid, weights = lebedev_tensors(points, dtype=torch.double)
    q = grid.new_tensor([[math.sqrt(2.), 0.], [0., 0.]])
    k = grid.new_tensor([[0., 0.], [1., 0.]])
    v = grid.new_tensor([[0.], [1.]])

    def evaluate(pos):
        x = grid.new_tensor(pos, requires_grad=True)
        value = linear_efa_aggregate(q, k, v, x, grid.new_tensor([omega]), grid, weights,
                                     torch.zeros(2, dtype=torch.long), num_graphs=1).sum()
        grad, = torch.autograd.grad(value, x)
        return float(value.detach()), -grad.numpy()

    return evaluate


def probe(factory, points, omega):
    # Proper rotation with rational entries. Rows are the rotated axes.
    rotation = np.array([[1., 2., 2.], [-2., -1., 2.], [2., -2., 1.]]) / 3
    evaluate = factory(points, omega)
    for d in (3., 6., 12.):
        x = np.array([[0., 0., 0.], [d, 0., 0.]])
        a, f = evaluate(x)
        b, g = evaluate(x @ rotation)
        returned = g @ rotation.T
        yield dict(backend=factory.__name__, points=points, distance=d, omega=omega, scalar=a, rotated=b,
                   forces=f.tolist(), returned=returned.tolist(), delta_E=abs(a-b),
                   delta_Fa=float(np.linalg.norm(returned-f)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", action="store_true")
    args = parser.parse_args()
    for count in (6, 26, 146):
        for frequency in (0., math.pi/4):
            for row in probe(upstream if args.upstream else native, count, frequency):
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
