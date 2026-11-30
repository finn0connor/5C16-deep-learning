# Lab 7: Fast Single-Image Super-Resolution (×4)

In this project, we were given a small, blurry 32 × 32 image and the goal was to produce a sharp 128 × 128 version (4 times bigger in each direction). It had to be fast enough for live video, so around 30 frames per second (about 33 ms per frame), and use fewer than 5 million parameters.

This is hard because shrinking an image throws information away. Each small pixel stands for a 4 × 4 block of 16 original pixels, so the model has to guess the missing detail. It learns to guess well by studying around 15,600 example pairs of small and big images.

| | PSNR | SSIM | Parameters | Time per frame |
|---|---|---|---|---|
| Bicubic interpolation (baseline) | 25.39 dB | 0.606 | 0 | – |
| **This model** | **26.69 dB** | **0.677** | **245,507** | **0.71 ms (Colab T4)** |

## Basic guide

- **An image is a grid of numbers:** a 32 × 32 colour image is 3 × 32 × 32 numbers (red, green and blue values), each between 0 and 1.
- **A neural network is a function with adjustable numbers called weights (parameters):** it takes the small image in and outputs a big image. This network has 245,507 weights.
- **Training is done to find good weights:** the network is shown an input, its output is compared with the correct answer, and it measures how wrong it is (the **loss**). Every weight is then nudged slightly in the direction that reduces the loss. This is repeated thousands of times to minimise the loss.
- **Calculus works out which way to nudge each weight:** the chain rule is used to backpropagate through the network and find the derivative of the loss with respect to each weight (Handout 05). The **optimiser** then decides how big each nudge is.

---

## 1. The data

1. **Scale to [0, 1].** The 17,354 images are stored with pixel values 0–255, so they are divided by 255. Keeping inputs small and on a consistent scale keeps training stable.
2. **Split 90/10 into training and validation sets** with `train_test_split(test_size=0.1, random_state=42)`, as in Lab 5. The model only learns from the 15,618 training images. The 1,736 validation images are never trained on, so they show how well the model handles images it has **never seen** (Handout 04).
3. **Make the inputs.** Each 128 × 128 image is shrunk ×4 to 32 × 32 with `rescale`. The small image is the **input** and the original is the **target**. `anti_aliasing=True` blurs slightly before shrinking, like a real camera, so fine patterns don't turn into false patterns.
4. **Augment with flips.** During training, each pair is randomly mirrored left-right half the time. A mirrored image is still a realistic image, so this gives the model more variety for free (Handout 07). Both images in a pair are flipped together so they still match.
5. **Mini-batches.** The `DataLoader` groups the pairs into batches of 32 and shuffles them every epoch. The weights are updated once per batch, using the *average* error over the 32 images. That is less noisy than one image at a time and much faster than the whole dataset at once (Handout 05). One pass through the training set (an **epoch**) is 489 updates.

---

## 2. The model (`models.py`)

The key idea is that the network doesn't draw the whole big image. It only adds the **missing detail** on top of a simple enlargement:

$$\hat{y} = \underbrace{\text{bicubic}(x)}_{\text{fixed, no learning}} + \underbrace{f_\theta(x)}_{\text{learned detail}}$$

Bicubic interpolation already gets the colours and shapes right but looks blurry. The network only learns the correction that sharpens it. This is **residual learning**, the same idea as ResNet's skip connections, applied to super-resolution in VDSR (Kim et al., 2016).

### Shapes through the network

| Step | Shape (B = batch size) |
|---|---|
| input `x` | (B, 3, 32, 32) |
| after `conv1`–`conv4` | (B, 64, 32, 32): 64 feature maps |
| after `up1` | (B, 64, 64, 64) |
| after `up2` | (B, 64, 128, 128) |
| after `conv_out` = `detail` | (B, 3, 128, 128) |
| `output` = bicubic + detail | (B, 3, 128, 128) |

### Layer by layer

```python
class SuperResolutionModel(nn.Module):
    def __init__(self, channels=64):
```
`nn.Module` is PyTorch's base class for networks: it keeps track of every layer's weights, so they can be handed to the optimiser, moved to the GPU and saved. `channels` is the network's **width**, i.e. how many feature maps each hidden layer has. 64 was chosen from the experiments: 32 → 64 gained 0.09 dB, and 64 → 128 gained nothing.

```python
self.conv1 = nn.Conv2d(3, channels, kernel_size=3, padding='same')
```
**Convolution** (Handout 06). For each of the 64 output channels there is a learned 3 × 3 × 3 **filter**. It slides over every pixel, multiplies the 3 × 3 neighbourhood in all 3 colour channels by its 27 weights, adds them up and adds a bias:

$$\text{out}_k(i,j) = b_k + \sum_{c}\sum_{a=-1}^{1}\sum_{b=-1}^{1} w_{k,c,a,b}\; x_c(i+a,\, j+b)$$

- Training turns each filter into a **pattern detector**: an edge, a colour gradient, a texture.
- The **same filter is used at every position** (weight sharing), which is why convolutions need far fewer weights than fully connected layers.
- `padding='same'` adds a border of zeros so the output stays 32 × 32, as in Lab 5.
- Parameters: $3\times64\times3\times3 + 64 = 1{,}792$.

```python
self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding='same')
self.conv3 = ...
self.conv4 = ...
```
Three more 64 → 64 convolutions. Each filter now looks at a 3 × 3 patch of **all 64 feature maps**, so later layers combine simple patterns (edges) into more complex ones (corners, textures). Each 3 × 3 layer widens what a pixel can "see" by one pixel on each side, so after 4 layers each feature depends on a **9 × 9 patch** of the small image. Parameters: $64\times64\times9 + 64 = 36{,}928$ each.

```python
self.up1 = nn.ConvTranspose2d(channels, channels, kernel_size=4, stride=2, padding=1)
self.up2 = nn.ConvTranspose2d(channels, channels, kernel_size=4, stride=2, padding=1)
```
**Transposed convolutions** are the learned upsampling layers (Handout 06). Each input pixel "stamps" a learned 4 × 4 pattern onto the output, with stamps 2 pixels apart, adding up where they overlap. This is the same as inserting zeros between pixels and then convolving, so the network **learns** how to fill in the new pixels.

- Output size: $(n-1)\times\text{stride} - 2\times\text{padding} + \text{kernel} = (32-1)\times2 - 2 + 4 = 64$, then 128.
- Kernel 4 is divisible by stride 2, so every output pixel gets the same number of contributions. This avoids checkerboard patterns (Odena et al., 2016).
- Parameters: $64\times64\times4\times4 + 64 = 65{,}600$ each.

```python
self.conv_out = nn.Conv2d(channels, 3, kernel_size=3, padding='same')
nn.init.normal_(self.conv_out.weight, std=0.001)
nn.init.zeros_(self.conv_out.bias)
```
The **output layer** turns the 64 feature maps into a 3-channel (RGB) **detail image**. Parameters: $64\times3\times9 + 3 = 1{,}731$.

It starts with **tiny weights**, so at first the detail is about zero and the untrained model outputs roughly the bicubic image (25.4 dB). Training starts from a sensible baseline instead of random noise. The weights aren't exactly zero, because weights that start identical get identical updates and never become different (Handout 07).

**Total: $1{,}792 + 3\times36{,}928 + 2\times65{,}600 + 1{,}731 = 245{,}507$ parameters**, about 5% of the 5M limit.

### The forward pass

```python
upscaled = F.interpolate(x, scale_factor=4, mode='bicubic', align_corners=False)
```
The fixed **bicubic** enlargement. Each new pixel is a smooth weighted average of the nearest 4 × 4 original pixels. No learned weights.

```python
out = F.relu(self.conv1(x))
out = F.relu(self.conv2(out))
out = F.relu(self.conv3(out))
out = F.relu(self.conv4(out))
```
Feature extraction, with **ReLU** after each convolution: $\text{ReLU}(z) = \max(0, z)$.

- Without it, stacked convolutions would collapse into one linear operation, no more powerful than a single layer. ReLU's bend at 0 lets the network build non-linear functions.
- Its gradient is 1 for positive inputs, so learning signals don't shrink as they pass back through the layers (vanishing gradients, Handout 05).
- All of this runs at **32 × 32**. A convolution's cost grows with the number of pixels, so this is 16× cheaper than at 128 × 128. That's the main reason the model is fast.

```python
out = F.relu(self.up1(out))      # 64 x 64
out = F.relu(self.up2(out))      # 128 x 128
detail = self.conv_out(out)
```
Learned enlargement, then the detail image. There's **no ReLU on `conv_out`**, because the detail must be able to be **negative**: sharpening an edge means darkening one side and brightening the other. (`up2` is actually the most expensive layer, because its output is 128 × 128, which is why the thinking layers are kept at 32 × 32.)

```python
output = upscaled + detail
if not self.training:
    output = torch.clamp(output, 0, 1)
```
**Residual learning:** the network only learns the difference between the blurry bicubic image and the real one, which is a small, mostly-zero signal and much easier to learn. The derivative of `output` with respect to `detail` is exactly 1, so the error signal reaches the network undiluted.

The output is clamped to the valid range [0, 1] only when **evaluating**. During training, clamping would give zero gradient to any pixel outside [0, 1], so it could never be corrected.

---

## 3. Measuring quality

**PSNR** is the mean squared error on a decibel scale (higher is better):

$$\text{MSE} = \frac{1}{N}\sum_i (\hat y_i - y_i)^2, \qquad \text{PSNR} = 10\log_{10}\frac{1}{\text{MSE}}\ \text{dB}$$

+1 dB means about 21% less squared error ($10^{-0.1}\approx0.79$). It is computed per image, then averaged.

**SSIM** compares small windows of the two images on brightness $\mu$, contrast $\sigma$ and structure $\sigma_{xy}$ (Wang et al., 2004). It ranges from 0 to 1, higher is better, and it is closer to what looks right to a person:

$$\text{SSIM} = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy}+C_2)}{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)}$$

Two metrics are used because any single one only captures part of the picture (Handout 04). The **baseline** is plain bicubic upscaling (25.39 dB, 0.606), and the model is only useful if it beats it.

---

## 4. Training

```python
num_epochs = 20
torch.manual_seed(0)
sr_model = SuperResolutionModel()
```
20 epochs is about 9,800 weight updates; the validation PSNR had levelled off by then. The fixed **seed** makes the starting weights, shuffling and flips the same every run, so any difference between experiments comes from the change being tested.

```python
criterion = nn.L1Loss()
```
The **loss**, i.e. how wrong the output is: $L_1 = \frac{1}{N}\sum_i |\hat y_i - y_i|$. MSE squares errors, so when the model is unsure it plays safe by predicting the **average** of the plausible answers, which looks blurry. L1 punishes all errors in proportion (its gradient is just ±1). EDSR (Lim et al., 2017) recommends L1 for super-resolution; in my runs L1 and MSE scored about the same.

```python
optimizer = optim.Adam(sr_model.parameters(), lr=0.001)
```
The **optimiser** updates the weights. Plain gradient descent is $w \leftarrow w - \eta\,\partial L/\partial w$. Adam keeps a running average of each weight's gradient ($m$, which smooths out noise, like momentum) and of its squared gradient ($v$, how big its gradients usually are):

$$m \leftarrow 0.9\,m + 0.1\,g, \qquad v \leftarrow 0.999\,v + 0.001\,g^2, \qquad w \leftarrow w - \eta\,\frac{\hat m}{\sqrt{\hat v}+\epsilon}$$

Dividing by $\sqrt{\hat v}$ gives each weight its own step size. The base learning rate $\eta = 0.001$ is the starter notebook's choice.

```python
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
```
**Cosine annealing** (Handout 07; Loshchilov & Hutter, 2017) lowers the learning rate along half a cosine:

$$\eta_t = \tfrac12\,\eta_{max}\left(1+\cos\frac{\pi t}{T}\right)$$

It starts at 0.001, is 0.0005 halfway, and approaches 0 at the end. Big steps early make fast progress; small steps at the end let the weights settle instead of bouncing around. In my experiments it removed the jitter at the end of training.

```python
sr_model.to(device)
```
Moves the weights to the GPU, which does the millions of multiply-adds in parallel.

### One training step

```python
for epoch in range(num_epochs):
    sr_model.train()
    for batch_idx, (lr_images, hr_images) in enumerate(training_dataloader):
        outputs = sr_model(lr_images)             # forward pass
        loss = criterion(outputs, hr_images)      # how wrong the output is
        optimizer.zero_grad()                     # clear old gradients
        loss.backward()                           # backpropagation
        optimizer.step()                          # update the weights
    scheduler.step()                              # lower the learning rate
```

1. **`train()`** switches to training mode (here, it turns the clamp off).
2. **Forward pass:** the batch of 32 goes through the network. PyTorch records every operation so it can work backwards later.
3. **Loss:** one number, the average absolute pixel error over the batch. A loss of about 0.036 means pixels are off by about 0.036 on average, roughly 9 levels out of 255.
4. **`zero_grad()`:** PyTorch *adds* new gradients to old ones, so they are reset first.
5. **`backward()`:** **backpropagation** applies the chain rule backwards through the recorded operations (loss → `conv_out` → `up2` → `up1` → `conv4` … → `conv1`) to get $\partial L/\partial w$ for all 245,507 weights. None of it goes into the bicubic branch, which has no weights.
6. **`step()`:** Adam updates every weight. This is where the network actually learns.
7. **`scheduler.step()`** after each epoch moves the learning rate along the cosine curve.

### Checking progress

```python
sr_model.eval()
val_psnr, val_ssim = evaluate(sr_model)
```
After each epoch the model switches to evaluation mode (clamp on) and is scored on the **unseen** validation images inside `torch.no_grad()` (no gradients needed, which saves memory and time). If the training loss kept falling while the validation score got worse, the model would be overfitting. Here they improved together and levelled off.

---

## 5. Speed

```python
x = torch.rand(1, 3, 32, 32).to(device)
for _ in range(10): sr_model(x)        # warm-up
torch.cuda.synchronize()
start = time.time()
for _ in range(100): sr_model(x)
torch.cuda.synchronize()
```
- **One image at a time,** because live video arrives one frame at a time.
- **Warm-up runs** skip the GPU's one-off setup costs.
- **`synchronize()`** waits for the GPU to finish. GPU calls run in the background, so without it you'd only be timing how long it takes to queue the work.

Result: **0.71 ms per frame on a Colab T4**, about 45× inside the 33 ms budget.

---

## 6. Saving

```python
torch.save(sr_model, 'model.pth')
loaded = torch.load('model.pth', weights_only=False)
```
This saves the **whole model** (structure and weights), as the brief requires, so the grader can load and run it directly. Saving `state_dict()` instead would store only the weights, which the grader can't run on its own. The load cell reloads the file and checks it gives the same score.

---

## 7. How I got here

Each run changed one thing from the best model so far:

- **Longer training** (10 → 30 epochs) helped a little, then levelled off at about 26.7 dB.
- **L1 vs MSE** made no measurable difference.
- **Width:** 64 channels gained 0.09 dB over 32; 128 channels gained nothing, so I kept 64.
- **Cosine learning rate:** no gain, but it removed the end-of-training jitter, so I kept it.
- **Depth:** 8 plain layers was worse, with a *higher* training loss. That's an optimisation problem, not overfitting. ResNet-style skip connections fixed it, but it only matched 4 layers, so I kept the smaller model.
- **Ablations:** removing the bicubic shortcut cost 0.23 dB and made training unstable, the biggest single effect. Removing flips cost 0.06 dB.
- **Brightness only:** predicting a single brightness-detail map kept 96% of the gain, following the brief's hint that the eye is more sensitive to luminance than colour.

Every variant hit the same ceiling of about 26.8 dB. The limit is the information lost when the image is shrunk, not the size of the model. With a pixel-wise loss, the model predicts the **average** plausible detail, so fine texture stays smooth. GAN-based methods such as SRGAN (Ledig et al., 2017) invent realistic texture instead, at the cost of a lower PSNR. That's the natural next step.

## References

- Lab 7 starter notebook; F. Pitié, 4C16/5C16 lecture handouts 04–07, Trinity College Dublin.
- J. Kim, J. K. Lee, K. M. Lee. *Accurate Image Super-Resolution Using Very Deep Convolutional Networks (VDSR).* CVPR 2016.
- B. Lim et al. *Enhanced Deep Residual Networks for Single Image Super-Resolution (EDSR).* CVPR Workshops 2017.
- K. He et al. *Deep Residual Learning for Image Recognition.* CVPR 2016.
- I. Loshchilov, F. Hutter. *SGDR: Stochastic Gradient Descent with Warm Restarts.* ICLR 2017.
- A. Odena, V. Dumoulin, C. Olah. *Deconvolution and Checkerboard Artifacts.* Distill 2016.
- Z. Wang et al. *Image Quality Assessment: From Error Visibility to Structural Similarity.* IEEE TIP 2004.
- C. Ledig et al. *Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network (SRGAN).* CVPR 2017.
