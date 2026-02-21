import jax
import jax.numpy as jnp
import flax.linen as nn
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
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

def evaluate():
    model = TinyViT(num_classes=10)
    rng = jax.random.key(0)
    dummy_input = jnp.ones([1, 32, 32, 3])
    variables = model.init(rng, dummy_input, train=False)
    params = variables['params']
    
    with open("vit_weights.msgpack", "rb") as f:
        params = serialization.from_bytes(params, f.read())

    ds = tfds.load('cifar10', split='test', batch_size=6)
    raw_batch = next(iter(tfds.as_numpy(ds)))
    
    images = raw_batch['image'].astype(jnp.float32) / 255.0
    labels = raw_batch['label']
    
    logits = model.apply({'params': params}, images, train=False)
    preds = jnp.argmax(logits, axis=-1)
    
    label_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    
    plt.figure(figsize=(12, 8))
    for i in range(6):
        plt.subplot(2, 3, i+1)
        plt.imshow(raw_batch['image'][i])
        title_color = 'green' if preds[i] == labels[i] else 'red'
        plt.title(f"Pred: {label_names[preds[i]]}\nTrue: {label_names[labels[i]]}", color=title_color)
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig("vit_predictions.png")
    print("Evaluation complete. Image saved as vit_predictions.png")

if __name__ == "__main__":
    evaluate()