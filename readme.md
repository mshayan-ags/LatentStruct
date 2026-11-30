**LatentStruct: A Reproducible Structurally Conditioned Diffusion Pipeline for Text-to-Image Synthesis**

Muhammad Shayan

---

## 1. Introduction

Text-to-image diffusion models have advanced rapidly, yet generating images that simultaneously satisfy an explicit geometric specification and a learned visual style remains a methodological and engineering challenge. Latent diffusion models (LDMs) made high-resolution synthesis tractable by operating in a compressed latent space [1], [2], and SDXL further improved fidelity through a larger UNet backbone and dual text encoders [3]. However, text prompts alone provide only weak spatial control: a caption can describe *what* should appear but not *where* edges, surfaces, and depth boundaries must lie. ControlNet addressed this by attaching a trainable side-branch that injects structural conditions—Canny edges, depth maps, segmentation, and related geometric transcripts—into a frozen diffusion backbone [4]. In parallel, parameter-efficient fine-tuning (PEFT) methods such as LoRA and DoRA have made it feasible to adapt large diffusion models to new visual domains without updating the full parameter set [5], [6].

These lines of work are usually pursued independently. A practitioner who wishes to fine-tune SDXL for a new domain *and* enforce structural control must combine a ControlNet checkpoint, a PEFT adapter, a latent-caching strategy, and a training harness from separate sources. Each component carries its own assumptions about resolution, normalization, text-encoder outputs, and edge-map preprocessing. When results fall short, it is difficult to attribute the shortfall to the conditioning signal, the adaptation method, or an incidental implementation mismatch. The absence of a documented, end-to-end reference pipeline means that structurally conditioned fine-tuning is difficult to reproduce and difficult to reason about: the same nominal configuration can yield materially different behaviour depending on how latents are scaled, which text-encoder layer supplies the embedding, and whether the condition is computed at training resolution or supplied as a precomputed artifact.

I propose **LatentStruct**, a reproducible training and evaluation pipeline that integrates SDXL, Canny and depth ControlNet conditioning, and PEFT adapters within a single configurable system. The pipeline precomputes and caches VAE latents and dual text-encoder embeddings, maintains an exponential moving average (EMA) of adapter weights, writes atomic checkpoints containing full optimizer and scheduler state, and records every run to a structured log so that a training session can be reconstructed from a configuration file and a random seed. Structural conditions are handled as first-class inputs: Canny edges and depth maps are computed at training resolution from the processed image, guaranteeing alignment with the latents, and the training loop is designed to accommodate additional geometric transcripts without modification. The pipeline is deliberately general rather than tied to a single visual domain, so that the same harness can be applied wherever structural control over generated imagery is required.

The contributions of this work are as follows:

1. **A reproducible structurally conditioned training pipeline.** LatentStruct couples SDXL, ControlNet, and PEFT adapters with cached latents and text embeddings, EMA, atomic checkpointing, resume logic, and structured run logging, so that a training run is reproducible from configuration and seed.
2. **Multi-condition structural integration.** The pipeline treats Canny edges, depth maps, and related geometric transcripts as configurable conditioning inputs, enabling controlled study of how condition type and conditioning scale affect structural adherence.
3. **An evaluation protocol that separates fidelity axes.** Distributional fidelity (FID), semantic alignment (CLIPScore), and geometric adherence to the supplied structural condition are reported as distinct measures, so that improvements in one are not conflated with improvements in another.
4. **Released artifacts.** Code, configuration files, and trained adapter weights will be released to support replication and downstream use.

The remainder of this paper reviews the relevant literature and positions LatentStruct relative to existing work.

---

## 2. Literature Review

### 2.1 Latent Diffusion and SDXL

Denoising diffusion probabilistic models (DDPMs) established iterative denoising as a strong generative paradigm [1]. Latent diffusion models moved the diffusion process into a compressed VAE latent space, reducing compute while preserving perceptual quality [2]. SDXL scaled this recipe with a three-times-larger UNet, a refinement stage, and dual text encoders (CLIP-L and CLIP-G), establishing a strong open base model for high-resolution text-to-image synthesis [3]. SDXL's architecture is directly relevant to structurally conditioned fine-tuning because its dual-encoder conditioning and larger backbone impose specific conventions on latent scaling, embedding extraction, and adapter placement. A pipeline that does not respect these conventions will train, but it will train on subtly mis-specified inputs—a failure mode that is invisible in loss curves and only surfaces in generated samples.

### 2.2 Structural Conditioning and ControlNet

ControlNet introduced a side-network architecture that clones the encoder blocks of a frozen diffusion model and injects spatial conditions through zero-initialized convolutions [4]. The original work demonstrated robust training across condition types—Canny edges, depth, segmentation, and human pose—and across dataset scales, establishing structural conditioning as a general mechanism rather than a task-specific trick. Surveys of controllable generation organize these approaches into explicit structural constraints (edges, depth, pose, segmentation) and implicit semantic guidance, noting that structural conditions provide the most direct handle on layout and geometry [7]. A recurring observation is that depth and edge signals are complementary: depth constrains low-frequency placement and distance, while edges constrain high-frequency contours and texture boundaries. Most controllable-generation systems, however, are described and evaluated as inference-time modules attached to a fixed base model; their integration with PEFT adapters during training, and the pipeline conventions that integration requires, are rarely specified in detail.

### 2.3 Parameter-Efficient Fine-Tuning

LoRA freezes the pretrained weights and learns low-rank decomposition matrices in selected layers, reducing trainable parameters and checkpoint size [5]. DoRA decomposes each pretrained weight into magnitude and direction components and applies LoRA to the directional update, preserving inference-time efficiency while altering the form of the learned update [6]. Surveys of PEFT for large models catalogue these and related adapters and describe their placement, rank, and scaling choices as the principal design decisions [8]. In diffusion fine-tuning, these choices interact with the conditioning pathway: adapter rank and target modules determine the capacity available to absorb a new visual domain, while the conditioning branch determines the geometry the model is asked to respect. The literature describes both mechanisms, but the pipeline-level conventions that allow them to be combined reproducibly—embedding caching, latent normalization, EMA of adapter weights—are typically left to implementation.

### 2.4 Efficient Training, Caching, and Reproducibility

Latent diffusion training repeatedly encodes the same images through the VAE and the same captions through the text encoders. Caching these intermediate representations before training eliminates redundant computation and allows the VAE and text encoders to be removed from GPU memory during adapter training; the trade-off is host-memory storage for the cached tensors. Caching is widely used in practitioner implementations but is seldom described as part of a reproducible training protocol, even though it fixes the exact latent and embedding tensors seen during training and therefore constrains what can be reproduced later. Reproducibility in diffusion fine-tuning additionally requires deterministic seeding, EMA of adapter weights, atomic checkpoint writes that include optimizer and scheduler state, and explicit resume semantics that fail loudly rather than silently restarting. These engineering properties are prerequisites for treating any reported result as attributable to a design choice rather than to run-to-run variation.

### 2.5 Evaluation of Structurally Conditioned Generation

FID measures the distance between generated and real image distributions and remains the most widely reported distributional metric [9]. CLIPScore provides a reference-free measure of prompt–image semantic alignment [10]. Neither metric directly measures whether a generated image respects a supplied edge or depth map: a model can produce highly realistic, semantically on-prompt images whose contours bear little relation to the conditioning signal. Structural adherence must therefore be evaluated separately, for example by comparing generated contours against the conditioning map or by measuring depth consistency between condition and output. A faithful evaluation of a structurally conditioned pipeline should report distributional fidelity, semantic alignment, and geometric adherence as distinct axes, because a pipeline can improve one while degrading another.

### 2.6 Synthesis and Gap

The literature has produced strong base models [3], effective structural conditioning mechanisms [4], and efficient adaptation methods [5], [6], [8]. What it has not produced is a **documented, end-to-end, reproducible integration** of these components. Existing descriptions typically specify the adapter or the conditioning module while leaving the surrounding pipeline implicit: the resolution at which conditions are computed, the layer from which text embeddings are drawn, the scaling applied to cached latents, and the checkpoint and resume semantics are treated as implementation detail rather than as part of the method. This omission has two consequences. First, structurally conditioned fine-tuning is hard to reproduce, because the undocumented conventions materially affect training. Second, reported structural adherence is hard to interpret, because distributional fidelity, semantic alignment, and geometric adherence are rarely separated.

LatentStruct addresses this gap by treating the pipeline itself as the object of study. It fixes the data, resolution, captioning, caching, and evaluation protocol; documents the conventions that connect SDXL, ControlNet, and PEFT adapters; exposes condition type and conditioning scale as explicit configuration; and reports fidelity and structural adherence on separate axes. The result is a reference implementation in which a structurally conditioned fine-tuning run is reproducible from configuration and seed, and in which the contribution of the conditioning pathway to the final output can be examined directly rather than inferred.

---

**References**

[1] J. Ho, A. Jain, and P. Abbeel, "Denoising diffusion probabilistic models," in *Proc. NeurIPS*, 2020.

[2] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, "High-resolution image synthesis with latent diffusion models," in *Proc. IEEE/CVF CVPR*, 2022, pp. 10674–10685.

[3] D. Podell *et al.*, "SDXL: Improving latent diffusion models for high-resolution image synthesis," in *Proc. ICLR*, 2024.

[4] L. Zhang, A. Rao, and M. Agrawala, "Adding conditional control to text-to-image diffusion models," in *Proc. IEEE/CVF ICCV*, 2023, pp. 3836–3847.

[5] E. J. Hu *et al.*, "LoRA: Low-rank adaptation of large language models," in *Proc. ICLR*, 2022.

[6] S.-Y. Liu *et al.*, "DoRA: Weight-decomposed low-rank adaptation," in *Proc. ICML*, 2024.

[7] "Controllable image synthesis methods, applications and challenges: A comprehensive survey," Springer, 2024.

[8] Z. Han, C. Gao, J. Liu, J. Zhang, and S. Q. Zhang, "Parameter-efficient fine-tuning for large models: A comprehensive survey," *arXiv preprint arXiv:2403.14608*, 2024.

[9] M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, and S. Hochreiter, "GANs trained by a two time-scale update rule converge to a local Nash equilibrium," in *Proc. NeurIPS*, 2017, pp. 6626–6637.

[10] J. Hessel, A. Holtzman, M. Forbes, R. L. Bras, and Y. Choi, "CLIPScore: A reference-free evaluation metric for image captioning," in *Proc. EMNLP*, 2021.
