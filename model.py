import jax
import optax

from jax import random, lax, numpy as jnp
from flax import linen as nn
from flax.training.train_state import TrainState
from chex import Array, PRNGKey

from typing import Callable
from functools import partial

from ops import mutation, crossover, elitism, replace
from helpers import *
    

class DGAStep(nn.Module):
    predictor: nn.Module
    fitness_fn: Callable[[Array], Array]
    generations: int
    
    @nn.checkpoint
    @nn.compact
    def __call__(self, pop: Array, t: int) -> tuple[Array, None]:
        pop = jnp.clip(pop, -3, 3)
        fitness = z_score(self.fitness_fn(pop))
        
        features = self.features(pop, fitness)
        x = self.predictor(features)[:, None, None, :]
        
        temp = x[..., 0] * 3 + 0.1
        mut_rate = x[..., 1] * 0.5
        
        cross_key, mutate_key = random.split(self.make_rng('ops'))
        
        elites = elitism(pop, fitness)
        new_pop = crossover(cross_key, pop, fitness, t=temp)
        new_pop = mutation(mutate_key, new_pop, mut_rate)
        new_pop = replace(new_pop, fitness, elites)
        return new_pop, None
    
    def features(
        self,
        population: Array,
        fitness: Array,
    ) -> Array:        
        mean = population.mean(1).mean(-1, keepdims=True)
        std = population.std(1).mean(-1, keepdims=True)

        features = jnp.concat([
            mean, std, 
        ], axis=1)
        return features


class DGA(nn.Module):
    fitness_fn: Callable[[Array], Array]
    hidden_dim: int = 4

    @nn.compact
    def __call__(
        self,
        population: Array,
        generations: int = 1,
    ):
        predictor = nn.Sequential([
            nn.Dense(self.hidden_dim), 
            partial(nn.leaky_relu, negative_slope=0.1),
            nn.Dense(2),
            lambda x: nn.tanh(x) / 2 + 0.5
        ])
        
        dga = nn.scan(
            DGAStep,
            variable_broadcast='params',
            split_rngs={'params': False, 'ops': True},
        )(predictor, self.fitness_fn, generations)

        population, _ = dga(population, jnp.arange(generations))
        return population

    def train_state(self, key, init_fn, tx):
        key, init_key = random.split(key)
        vars = self.init(key, init_fn(init_key))
        state = TrainState.create(
            apply_fn=self.apply, 
            params=vars['params'], 
            tx=tx,
        )
        return state


def train(
    key: PRNGKey, 
    fitness_fn: Callable[[Array], Array],
    init_fn: Callable[[PRNGKey], Array], 
    state: TrainState, 
    generations: tuple[int],
    epochs: int
) -> tuple[TrainState, Array]:    
    init_key, ops_key = random.split(key)
    
    def train_epoch(state: TrainState, i: int):        
        pop = init_fn(random.fold_in(init_key, i))
        
        def loss_fn(params):
            x = state.apply_fn(
                {'params': params}, 
                population=pop,
                generations=generations,
                rngs={'ops': ops_key}
            )
            loss = fitness_fn(x).min(-1).mean()
            return loss
            
        loss, grads = jax.value_and_grad(loss_fn)(state.params)
        jax.debug.print("epoch {}: loss\t{:.6f}", i + 1, loss)
        state = state.apply_gradients(grads=grads)
        return state, loss
    
    state, losses = lax.scan(train_epoch, state, jnp.arange(epochs))
    return state, losses


def evaluate(key: PRNGKey, state: TrainState, init_fn, generations: int):
    init_key, ops_key = random.split(key)
    pop = state.apply_fn(
        {'params': state.params}, 
        population=init_fn(init_key),
        generations=generations,
        rngs={'ops': ops_key}
    )
    return pop
    

if __name__ == '__main__':           
    fitness_fn = ackley
    
    init_fn = partial(
        random.uniform,
        shape=(64, 50, 30),
        minval=-3,
        maxval=+3
    )

    key = random.key(42)
    dga = DGA(fitness_fn)
    
    tx = optax.adam(1e-2)
    state = dga.train_state(key, init_fn, tx=tx)
    
    key, train_key = random.split(key)
    state, losses = train(
        train_key, 
        fitness_fn,
        init_fn, 
        state,
        generations=100,
        epochs=10
    )

    pop = evaluate(key, state, init_fn, 100)
    idx = jnp.argmin(fitness_fn(pop))
    best = pop.reshape(-1, pop.shape[-1])[idx]
    print(best)
    print(fitness_fn(best))
