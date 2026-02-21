import jax
import jax.numpy as jnp
import flax.linen as nn
from flax.training import train_state
import optax
import tensorflow_datasets as tfds
import numpy as np
from flax import serialization

class TinyViT(nn.Module):
    num_classes: int
    patch_size: int = 4
    hidden_size: int = 128
    num_heads: int = 4
    num_layers: int = 3
    mlp_dim: int = 256

    @nn.compact
    def __call__(self, x, train: bool):
        b, h, w, c = x.shape
        p = self.patch_size
        x = nn.Conv(features=self.hidden_size, kernel_size=(p, p), strides=(p, p), padding='VALID')(x)
        x = jnp.reshape(x, (b, -1, self.hidden_size))
        
        cls_token = self.param('cls_token', nn.initializers.normal(stddev=0.02), (1, 1, self.hidden_size))
        cls_token = jnp.tile(cls_token, (b, 1, 1))
        x = jnp.concatenate([cls_token, x], axis=1)

        pe = self.param('pos_embedding', nn.initializers.normal(stddev=0.02), (1, x.shape[1], self.hidden_size))
        x = x + pe

        for _ in range(self.num_layers):
            y = nn.LayerNorm()(x)
            y = nn.SelfAttention(num_heads=self.num_heads)(y)
            x = x + y
            y = nn.LayerNorm()(x)
            y = nn.Dense(features=self.mlp_dim)(y)
            y = nn.gelu(y)
            y = nn.Dense(features=self.hidden_size)(y)
            x = x + y

        x = nn.LayerNorm()(x)
        x = x[:, 0]
        x = nn.Dense(features=self.num_classes)(x)
        return x

def augment(image, rng):
    rng_flip, rng_bright = jax.random.split(rng)
    image = jax.image.random_flip_left_right(rng_flip, image)
    image = jax.image.random_brightness(rng_bright, image, max_delta=0.1)
    return image

def create_train_state(rng, learning_rate):
    model = TinyViT(num_classes=10)
    variables = model.init(rng, jnp.ones([1, 32, 32, 3]), train=False)
    params = variables['params']
    schedule = optax.linear_schedule(init_value=learning_rate, end_value=1e-5, transition_steps=2000)
    tx = optax.adamw(learning_rate=schedule, weight_decay=1e-4)
    return train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)

@jax.jit
def train_step(state, batch, rng):
    def loss_fn(params):
        logits = state.apply_fn({'params': params}, batch['image'], train=True)
        one_hot = jax.nn.one_hot(batch['label'], 10)
        loss = optax.softmax_cross_entropy(logits=logits, labels=one_hot).mean()
        return loss, logits

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, logits), grads = grad_fn(state.params)
    state = state.apply_gradients(grads=grads)
    acc = jnp.mean(jnp.argmax(logits, -1) == batch['label'])
    return state, loss, acc

def get_datasets():
    ds_builder = tfds.builder('cifar10')
    ds_builder.download_and_prepare()
    train_ds = tfds.as_numpy(ds_builder.as_dataset(split='train', batch_size=128, shuffle_files=True))
    return train_ds

def train():
    main_rng = jax.random.key(42)
    main_rng, init_rng = jax.random.split(main_rng)
    state = create_train_state(init_rng, 5e-4)
    train_ds = get_datasets()

    vmap_augment = jax.vmap(augment, in_axes=(0, 0))

    for epoch in range(20):
        losses, accs = [], []
        for raw_batch in train_ds:
            main_rng, aug_rng = jax.random.split(main_rng)
            aug_rngs = jax.random.split(aug_rng, raw_batch['image'].shape[0])
            
            images = raw_batch['image'].astype(jnp.float32) / 255.0
            images = vmap_augment(images, aug_rngs)
            
            batch = {'image': images, 'label': raw_batch['label'].astype(jnp.int32)}
            state, loss, acc = train_step(state, batch, main_rng)
            losses.append(loss)
            accs.append(acc)
        
        print(f"Epoch {epoch+1:02d} | Loss: {np.mean(losses):.4f} | Acc: {np.mean(accs):.4f}")

    with open("vit_weights.msgpack", "wb") as f:
        f.write(serialization.to_bytes(state.params))

if __name__ == "__main__":
    train()