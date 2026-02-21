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

def get_attention_map(params, image):
    b, h, w, c = image.shape
    p, hidden_size, num_heads = 4, 128, 4
    head_dim = hidden_size // num_heads

    conv_w, conv_b = params['Conv_0']['kernel'], params['Conv_0']['bias']
    dn = jax.lax.conv_dimension_numbers(image.shape, conv_w.shape, ('NHWC', 'HWIO', 'NHWC'))
    x = jax.lax.conv_general_dilated(image, conv_w, (p, p), 'VALID', dimension_numbers=dn) + conv_b.reshape(1, 1, 1, -1)
    x = jnp.reshape(x, (b, -1, hidden_size))

    cls_token = params['cls_token']
    x = jnp.concatenate([jnp.tile(cls_token, (b, 1, 1)), x], axis=1)
    x = x + params['pos_embedding']

    for i in range(3):
        prefix = f'SelfAttention_{i}'
        y = nn.LayerNorm().apply({'params': params[f'LayerNorm_{i*2}']}, x)
        
        q_w = params[prefix]['query']['kernel'].reshape(hidden_size, num_heads, head_dim)
        q_b = params[prefix]['query']['bias'].reshape(num_heads, head_dim)
        k_w = params[prefix]['key']['kernel'].reshape(hidden_size, num_heads, head_dim)
        k_b = params[prefix]['key']['bias'].reshape(num_heads, head_dim)

        q = (jnp.einsum('bnc,chd->bnhd', y, q_w) + q_b).transpose(0, 2, 1, 3)
        k = (jnp.einsum('bnc,chd->bnhd', y, k_w) + k_b).transpose(0, 2, 1, 3)

        dots = jnp.matmul(q, k.transpose(0, 1, 3, 2)) / jnp.sqrt(head_dim)
        attn = jax.nn.softmax(dots, axis=-1)

        if i == 2: return attn

        v_w = params[prefix]['value']['kernel'].reshape(hidden_size, num_heads, head_dim)
        v_b = params[prefix]['value']['bias'].reshape(num_heads, head_dim)
        v = (jnp.einsum('bnc,chd->bnhd', y, v_w) + v_b).transpose(0, 2, 1, 3)
        
        out_w = params[prefix]['out']['kernel'].reshape(num_heads, head_dim, hidden_size)
        out_b = params[prefix]['out']['bias']
        
        attn_out = jnp.matmul(attn, v).transpose(0, 2, 1, 3)
        y_att = jnp.einsum('bnhd,hdc->bnc', attn_out, out_w) + out_b
        x = x + y_att
        
        ln2_y = nn.LayerNorm().apply({'params': params[f'LayerNorm_{i*2+1}']}, x)
        y_mlp = jnp.matmul(ln2_y, params[f'Dense_{i*2}']['kernel']) + params[f'Dense_{i*2}']['bias']
        y_mlp = nn.gelu(y_mlp)
        y_mlp = jnp.matmul(y_mlp, params[f'Dense_{i*2+1}']['kernel']) + params[f'Dense_{i*2+1}']['bias']
        x = x + y_mlp

def visualize():
    model = TinyViT(num_classes=10)
    rng = jax.random.key(0)
    init_vars = model.init(rng, jnp.ones([1, 32, 32, 3]), train=False)
    with open("vit_weights.msgpack", "rb") as f:
        params = serialization.from_bytes(init_vars['params'], f.read())

    ds = tfds.load('cifar10', split='test', batch_size=1)
    batch = next(iter(tfds.as_numpy(ds)))
    img = batch['image'].astype(jnp.float32) / 255.0

    attn_weights = get_attention_map(params, img)
    avg_attn = jnp.mean(attn_weights[0], axis=0)
    cls_to_patches = avg_attn[0, 1:]
    
    heatmap = jax.image.resize(cls_to_patches.reshape(8, 8), (32, 32), method='bilinear')

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1); plt.imshow(batch['image'][0]); plt.title("Input"); plt.axis('off')
    plt.subplot(1, 2, 2); plt.imshow(batch['image'][0]); plt.imshow(heatmap, cmap='jet', alpha=0.6)
    plt.title("Attention Visualization"); plt.axis('off')
    plt.savefig("attention_map.png")
    print("Success: attention_map.png generated.")

if __name__ == "__main__":
    visualize()