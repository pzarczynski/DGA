import jax
from jax import lax, random, numpy as jnp
from chex import PRNGKey, Array

from ops import elitism, crossover, mutation, replace
from helpers import *


def local_search(pop: Array, fitness_fn, steps: int, lr: float = 1e-4):
    def step_fn(x: Array, i: int):
        grad = jax.grad(lambda x: jnp.mean(fitness_fn(x)))(x)
        x -= lr * grad
        return x, None
    
    new_pop, _ = lax.scan(step_fn, pop, jnp.arange(steps))
    return new_pop


def dga(
    key: PRNGKey,
    fitness_fn,
    population: Array,
    generations: int,
    t_schedule,
    mr_schedule,
    lr_schedule,
    tune_generations: int = 5,
    tuning_steps: int = 10,
    print_generations: int = 1000
):
    def step_fn(carry, i):
        pop, key = carry
        fitness = fitness_fn(pop)
        
        lax.cond((i + 1) % print_generations == 0, 
                 lambda: jax.debug.print("generation {}:\t{:.6f}", 
                                         i+1, fitness.min()), 
                 lambda: None)
        
        t = t_schedule(i)
        mr = mr_schedule(i)
        
        key, cross_key, mut_key = random.split(key, 3)
        z = z_score(fitness)
        elite = elitism(pop, z, t=t) # [B, D]
        pop = crossover(cross_key, pop, z, t=t)
        pop = mutation(mut_key, pop, rate=mr)
        
        lr = lr_schedule(i)
        pop = lax.cond(
            (i + 1) % tune_generations == 0, 
            lambda: local_search(pop, fitness_fn, 
                                 steps=tuning_steps, lr=lr),
            lambda: pop
        )

        pop = replace(pop, z_score(fitness_fn(pop)), elite, t=t)        
        return (pop, key), fitness.min()

    (population, _), fitness = lax.scan(step_fn, (population, key), jnp.arange(generations))
    return population, fitness


if __name__ == '__main__':    
    # fitness_fn = rastrigin
    fitness_fn = ackley
    
    key, init_key = random.split(random.key(42))
    pop = random.uniform(init_key, (1, 50, 30), minval=-3, maxval=3)
    
    GEN = 10000
    pop, history = dga(
        key, fitness_fn, pop, GEN, 
        t_schedule=p_scheduler(GEN, 0.1, 2, p=2), 
        mr_schedule=exp_scheduler(GEN, 0.2, 1e-6),
        lr_schedule=exp_scheduler(1e-3, 1e-5)
    )
    
    ax, fig = smooth_lineplot(history, alpha=0.95)
    ax.set_yscale('log')
    ax.set_title("Ackley function convergence")
    ax.set_xlabel('Generation')
    ax.set_ylabel('Fitness')
    fig.tight_layout()
    fig.savefig("ackley")
    
    fitness = fitness_fn(pop)
    idx = jnp.argmin(fitness)
    print(pop.reshape(-1, pop.shape[-1])[idx])
    print(fitness.min())