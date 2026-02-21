# Vision Transformer in JAX/Flax

## Overview

A custom Vision Transformer (ViT) trained on CIFAR-10 from scratch. The model relies entirely on JAX and Flax for defining the architecture, managing state, and computing gradients, with no pre-trained weights used.

The model bypasses standard convolutions for feature extraction, instead flattening raw pixel patches and processing them through self-attention mechanisms to learn global image context.

### Technical Details

- **Architecture:** 3 transformer layers, 128 hidden dimensions, 4 attention heads, and a learnable [CLS] token
- **Optimization:** AdamW optimizer with weight decay and a linear learning rate decay schedule to stabilize late-stage convergence
- **Data Pipeline:** JAX-native functional augmentations (random flips and brightness) applied directly to batches using `jax.vmap`

## Results

- **Training Time:** 20 epochs
- **Peak Accuracy:** 63.6%
- **Architecture:** Patch Embedding + Multi-Head Self-Attention + MLP Head

![Prediction](./vit_predictions.png)

The prediction grid shows the model's inference on raw 32x32 CIFAR-10 test images. **Note:** The images appear blurry because CIFAR-10 is a low-resolution dataset with 32×32 pixel images—this is the native resolution of the dataset, not a rendering artifact. Green labels indicate correct predictions, while red indicates incorrect ones. Misclassifications, such as confusing a low-resolution airplane with an automobile, are mathematically consistent with the geometric overlaps at this scale.

![Attention-Map](./attention_map.png)

The attention map visualizes the self-attention weights of the [CLS] token from the final transformer layer. The heatmap overlay highlights the specific spatial patches the model focuses on (e.g., the face and neck of the horse) to make its final classification.

## Setup and Execution

### Install dependencies

```bash
pip install -r requirements.txt
```

### Train the model

Run the script with:

```bash
python train_vit.py
```

This executes the full 20-epoch training loop with on-the-fly augmentation and saves the trained parameters to `vit_weights.msgpack`.

### Generate predictions

Run inference and generate the 6-image prediction grid with:

```bash
python evaluate_vit.py
```

This loads the saved weights and outputs `vit_predictions.png` into the root directory.

### Visualize attention

Extract and visualize the attention heatmap with:

```bash
python visualize_attention.py
```

This performs a manual forward pass to isolate the query-key dot products, dropping `attention_map.png` into the root directory.