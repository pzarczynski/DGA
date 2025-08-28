import jax
from jax import random, numpy as jnp, nn as jnn

from chex import Array, PRNGKey


@jax.jit
def mutation(
    key: PRNGKey, 
    pop: Array, 
    rate: float, 
    t: float = 1.0,
) -> Array:    
    key, weights_key = random.split(key)
    weights_noise = random.normal(weights_key, pop.shape)
    weights = jnn.sigmoid(weights_noise / t)
    noise = random.normal(key, pop.shape)
    return pop + rate * noise * weights


@jax.jit
def selection(key: PRNGKey, scores: Array, t: float) -> Array:
    B, P = scores.shape
    probs = jnn.log_softmax(scores, axis=-1)
    noise = random.gumbel(key, (B, P, P))
    samples = probs[:, :, None] + noise
    return jnn.softmax(samples / t, axis=-1)


@jax.jit
def crossover(key: PRNGKey, pop: Array, scores: Array, t: float) -> Array:
    weights = selection(key, -scores, t)
    samples = pop[:, :, None, :] * weights[:, :, :, None]
    crossover = jnp.sum(samples, axis=-2)
    return crossover
    

@jax.jit
def elitism(
    pop: Array, 
    fitness: Array,
    t: float = 0.1
) -> Array:
    weights = jnn.softmax(-fitness / t, axis=-1)
    weighted_sum = jnp.sum(pop * weights[:, :, None], axis=1)
    return weighted_sum


@jax.jit
def replace(
    pop: Array, 
    fitness: Array, 
    elite: Array, 
    t: float = 0.1,
) -> Array:
    weights = jnn.softmax(fitness / t, axis=-1)
    weighted_diff = weights[:, :, None] * (elite[:, None, :] - pop)
    return pop + weighted_diff
