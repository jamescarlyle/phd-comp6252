# GTZAN Conditional Waveform GAN Investigation Report

## Overview

This report summarizes the debugging and experimentation carried out on a conditional GAN (cGAN) for labelled music generation using GTZAN. The central question was why generated clips tended to sound like similar static or screeching textures rather than distinct musical samples, even after long training runs and multiple architecture and loss-function adjustments. The work progressed through several stages: the original waveform cGAN, a first round of stabilization fixes, a sequence of shape-debugging passes, and then a final assessment that the model still produces artificial high-frequency artifacts rather than convincing audio.

## Problem Statement

The starting point was a raw-waveform cGAN conditioned on genre labels. The generator used a latent vector and label embedding, then upsampled through several ConvTranspose1d layers to produce audio, while the discriminator consumed the waveform and the label embedding and returned a binary real/fake score. Early training logs showed highly unstable adversarial dynamics: the discriminator often became extremely confident, the generator loss spiked, and all synthesized clips sounded nearly identical. The initial symptom was not just poor fidelity, but collapse toward a narrow noise-like sound with weak periodic structure.

## Original Architecture

The first version of the model used a fully connected projection from latent-plus-label input into a 1D feature map, followed by several transposed-convolution upsampling stages and a Tanh output. The discriminator used a mirror-like 1D convolutional stack, flattening the temporal features and concatenating the genre embedding before a final classification layer. This design was logically consistent for a conditional waveform GAN, but it was fragile: there was no batch normalization, the discriminator was comparatively strong, and the training objective used BCE with a Sigmoid discriminator output. That combination is known to encourage saturation and poor gradients when the discriminator becomes too good.

## First Stabilization Pass

The first set of changes focused on the most common GAN-stability remedies. The discriminator output was changed to logits, and `BCEWithLogitsLoss` replaced `BCELoss`. Batch normalization was added to the generatorâ€™s intermediate upsampling blocks and to parts of the discriminator, and the discriminator capacity was reduced. Real labels were smoothed to a range like 0.8â€“1.0 instead of hard 1s. Adam betas were changed to the more standard GAN setting `(0.5, 0.999)`. These changes improved the numerical behavior of training: the discriminator no longer collapsed immediately to near-zero loss, and the training curves became less extreme. However, the generated audio still sounded artificial and repetitive.

## Loss Behavior Over Time

The training logs provide a useful narrative. In the earliest runs, discriminator loss dropped near zero while generator loss stayed high or became erratic, which is a classic sign that the discriminator was overpowering the generator. After the first stabilization pass, the losses became less pathological, with discriminator loss often in a moderate range and generator loss fluctuating rather than exploding. Later runs showed periods where generator loss fell temporarily, then rose again, suggesting that the adversarial game was alive but not converging to a good audio distribution. Importantly, the loss curves became less useful as a quality signal than the audio itself: the samples still sounded like static, buzz, or screech rather than meaningful music.

## Shape Debugging

A major issue uncovered during this process was a mismatch between the generatorâ€™s output length, the real audio length in the dataset, and the discriminatorâ€™s inferred flatten size. The debug prints showed that the discriminatorâ€™s dummy input produced a conv output shaped like `[1, 256, 512]`, implying a flatten size of 131072, while the real audio clips were length 32768. Meanwhile, the generator initially produced only 16384-sample outputs, and later overshot to 65536 samples after architectural changes. This meant the generator and discriminator were operating at different temporal resolutions, which made the model inconsistent even if the losses did not immediately crash. The resolution debugging was therefore not a cosmetic issue: the generator and discriminator had to agree on exact clip length.

## Generator Output Fixes

Several iterations were spent aligning the generatorâ€™s output size. Because each ConvTranspose1d block with stride 4 multiplied the length by 4, the output length was highly sensitive to the number of blocks. Starting from 64 and using four blocks gave 16384, while five blocks gave 65536. The real dataset clips were 32768 samples long, so the generator needed to be reworked so that the final waveform length exactly matched that target. These debugging steps clarified that the waveform length mismatch was a primary architectural error, not just a side effect of training instability. Once the generator size was adjusted, the model could at least run end-to-end without shape failures.

## Audio Quality After Shape Fixes

Even after the shapes were made consistent, the generated audio still did not sound convincing. The most common description was â€œradio staticâ€ with periodicity, followed later by a harsh, screeching quality. That change in character is informative. The static-like output suggested the generator was learning a narrow band-limited texture and not using latent variation meaningfully. The screeching suggested aliasing or upsampling artifacts introduced by the transposed-convolution stack. So the model had moved from a purely collapsed texture toward a more structured but still unpleasant artifact pattern, which is a partial improvement in learning signal but not in perceptual quality.

## Interpretation of the Training Dynamics

The later training curves showed a more balanced adversarial game than the earliest runs, but not a healthy one. At times the discriminator loss rose sharply and generator loss fell briefly, then the pattern reversed. That indicates the two networks were chasing each other without settling into a useful equilibrium. In GAN terms, this is not unusual: losses can oscillate while samples remain bad. What matters is whether the generator learns diversity and temporal structure. Here, the answer appears to be no, or only very weakly so.

## Why the Audio Still Sounds Bad

The most likely reason for the screeching is that direct waveform generation with ConvTranspose1d is producing aliasing and periodic artifacts. Audio GAN literature repeatedly shows that raw-waveform synthesis is much harder than spectrogram-based generation, and upsampling blocks can introduce audible high-frequency structure. The model may also still be suffering from mode collapse, but the sound now points more strongly to a poor architectural prior than to a pure optimization failure. In other words, the generator is not merely failing to learn diversity; it is generating a kind of artifact-rich signal that the discriminator tolerates.

## Components and Their Status

| Component | Role | Current status |
|---|---|---|
| Latent input and label embedding | Condition the generator on noise and genre | Working mechanically, but latent variation does not yet produce convincing diversity |
| Generator dense projection | Lift latent vector into a temporal feature map | Working after shape fixes |
| Generator upsampling stack | Convert features into waveform | Architecturally weak; likely source of aliasing and screeching |
| Discriminator conv stack | Judge realism and label consistency | Works technically, but can still dominate training or become unstable |
| BCEWithLogitsLoss | Stabilize binary classification training | Better than raw BCE+Sigmoid, but not sufficient alone |
| BatchNorm and reduced D capacity | Improve optimization stability | Helped training curves, but did not solve perceptual quality |
| Label smoothing | Prevent D overconfidence | Useful, but limited benefit so far |
| Shape alignment | Ensure generator and discriminator agree on clip length | Critical fix; now appears to be resolved |

## What Worked Well

The shape debugging was the most clearly successful part of the investigation. It identified that the model had been training on inconsistent audio lengths, which would have made the discriminator and generator incompatible even if no explicit exception occurred. Switching to logits-based BCE also improved training stability compared to the earlier BCE+Sigmoid setup. Batch normalization and label smoothing helped moderate the most extreme loss swings. These changes made the training process more technically sound and eliminated some obvious failure modes.

## What Did Not Work Well

The core perceptual problem remains unsolved. The model still produces audio that is artificial, narrow in variation, and sometimes screechy. That means the current waveform architecture is not yet capturing musical structure or genre-specific patterns in a satisfying way. The losses also remain only weak indicators of quality: they fluctuate in plausible ranges while the actual audio remains poor. This suggests the model is learning a weak adversarial compromise rather than a true generative distribution over music clips.

## Recommended Next Steps

The most important next step is to move away from direct waveform generation and train on mel-spectrograms instead. This would turn the task into a 2D conditional generation problem that is much closer to standard GAN practice and is generally more stable for audio. A spectrogram GAN can then be converted back to waveform using a vocoder or Griffin-Lim, depending on the desired fidelity. If waveform generation must be retained, the generator should replace transposed convolutions with anti-aliased upsampling plus ordinary convolutions, and a spectral loss should be added to penalize screechy high-frequency artifacts. In parallel, sample diversity should be measured explicitly, not inferred from losses.

## Secondary Next Steps

Beyond the representation change, several smaller improvements may still be worthwhile. The discriminator could be weakened further by reducing capacity or updating it less frequently. Feature matching or minibatch discrimination could be added to encourage diversity and discourage collapse. The training loop should save periodic checkpoints and compare generated clips by ear and spectrogram, because the modelâ€™s losses are not sufficiently informative on their own. A more aggressive switch to WGAN-GP is also worth considering if the spectrogram route is not immediately feasible.

## Conclusion

This investigation showed that the original cGAN had both training instability and a shape mismatch problem, and that those issues were partially corrected through loss-function changes, normalization, and length alignment. However, the model still fails at the main goal: producing musically plausible and diverse audio. The resulting samples evolved from â€œstatic-likeâ€ to â€œscreeching,â€ which suggests that the system learned a stronger but still flawed audio prior rather than meaningful musical structure. The evidence points toward a fundamental representation issue, not just a hyperparameter issue. The best next move is to shift from raw-waveform generation to mel-spectrogram generation, while preserving the lessons learned from the debugging process.