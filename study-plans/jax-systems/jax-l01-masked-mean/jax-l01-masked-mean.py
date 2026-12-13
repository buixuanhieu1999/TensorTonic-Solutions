import jax
import jax.numpy as jnp

def masked_mean(x: jax.Array, mask: jax.Array, axis: int) -> jax.Array:
    """
    Returns a float32 array with the shape of x without the given axis, holding the mean of the valid entries.
    """
    
    a = jnp.where(mask, x, 0.0)
    
    count = jnp.sum(mask, axis=axis) 

    countt = jnp.maximum(count, 1) 

    result = jnp.sum(a, axis=axis) / countt

    return result
    
    
    pass
