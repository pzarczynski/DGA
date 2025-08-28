import jax
from jax import lax, numpy as jnp
from chex import Array

import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme()


def z_score(x: Array, axis=-1) -> Array:
    return (x - x.mean(axis, keepdims=True)) / x.std(axis, keepdims=True)


def ema(xs, alpha):
    def step(y, x):
        y = x + alpha * (y - x)
        return y, y
    return lax.scan(step, xs[0], xs)[1]


def smooth_lineplot(ys, alpha=0.8):
    xs = jnp.arange(ys.size)
    smooth_ys = ema(ys, alpha=alpha)
    fig, ax = plt.subplots(1, 1)
    sns.lineplot(x=xs, y=smooth_ys, ax=ax)
    return ax, fig

 
def rastrigin(x: Array, a=10):
    x *= 5.12 / 3
    return a * x.shape[-1] + jnp.sum(x**2 - a * jnp.cos(2 * jnp.pi * x), axis=-1)


def ackley(x: Array, a=20, b=0.2, c=2*jnp.pi):
    x *= 32.7 / 3
    d = x.shape[-1]
    term1 = -a * jnp.exp(-b * jnp.sqrt(jnp.sum(x**2, axis=-1) / d))
    term2 = -jnp.exp(jnp.sum(jnp.cos(c * x), axis=-1) / d)
    return term1 + term2 + a + jnp.exp(1.0)


def rosenbrock(x: Array, a=1.0, b=100.0):
    x0, x1 = x[..., :-1], x[..., 1:]
    return jnp.sum(b * (x1 - x0**2)**2 + (a - x0)**2, axis=-1)


def exp_scheduler(generations: int, init: float, final: float):
    @jax.jit
    def scheduler(i: int) -> float:
        return init * jnp.exp(jnp.log(final / init) * (i / generations))
    return scheduler 


def p_scheduler(generations: int, init: float, final: float, p: float = 1):
    @jax.jit
    def scheduler(i: int) -> float:
        return init - (init - final) * (i / generations) ** p
    return scheduler 


def constant_scheduler(value: float):
    @jax.jit
    def scheduler(i: int) -> float:
        return value
    return scheduler 