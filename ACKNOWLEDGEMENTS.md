# Acknowledgements & First-Finder Citations

`atlas-transformers` follows the **Thank -> Break -> Remake -> Cite First Finder** engineering standard.

## Upstream Engineering Gratitude

- **Hugging Face `transformers`** (pinned baseline `v4.57.3`, Apache-2.0): Thank you to the Hugging Face team and community contributors for establishing open configuration schemas (`config.json`), SafeTensors checkpoint layouts, and the reference implementations used as our differential fp32 parity oracle. `atlas-transformers` is an independent from-zero reimplementation built around a declarative family registry and canonical math primitives; it copies no upstream modeling files.
- **SafeTensors** (Hugging Face, Apache-2.0): Zero-pickle, memory-mappable tensor serialization format used exclusively for disk weight loading.

## Earliest Paper First-Finders

Every architectural primitive in `atlas_transformers/primitives.py` and `atlas_transformers/specs/registry.json` traces directly to its primary researchers:

1. **Scaled Dot-Product & Multi-Head Self-Attention (Transformer)** — Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS 2017.
2. **Bidirectional Transformer Encoder (BERT)** — Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2018). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL 2019. (And Liu et al., 2019, *RoBERTa*.)
3. **Autoregressive Pre-Norm Decoder (GPT-2)** — Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language Models are Unsupervised Multitask Learners*. OpenAI.
4. **Root Mean Square Layer Normalization (RMSNorm)** — Zhang, B., & Sennrich, R. (2019). *Root Mean Square Layer Normalization*. NeurIPS 2019.
5. **SwiGLU / GeGLU Gated MLPs & Multi-Query Attention (MQA)** — Shazeer, N. (2020). *GLU Variants Improve Transformer* (arXiv:2002.05202); Shazeer, N. (2019). *Fast Transformer Decoding: One Write-Head is All You Need* (arXiv:1911.02150).
6. **Vision Transformer (ViT)** — Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2020). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR 2021.
7. **Rotary Position Embedding (RoPE)** — Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding* (arXiv:2104.09864). (With YaRN scaling by Peng et al., 2023, arXiv:2309.00071.)
8. **Contrastive Language-Image Pre-training (CLIP)** — Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021). *Learning Transferable Visual Models From Natural Language Supervision*. ICML 2021.
9. **Sparse Mixture of Experts (MoE)** — Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., & Dean, J. (2017). *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*; Lepikhin, D. et al. (2020), *GShard*; Fedus, W., Zoph, B., & Shazeer, N. (2021), *Switch Transformers*.
10. **FlashAttention / IO-Aware Exact Attention** — Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Re, C. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS 2022.
11. **Whisper Encoder-Decoder Speech Transformer** — Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision*. ICML 2023.
12. **Grouped-Query Attention (GQA)** — Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebron, F., & Sanghai, S. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. EMNLP 2023.
13. **Sigmoid Loss Vision Pre-training (SigLIP)** — Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). *Sigmoid Loss for Language Image Pre-Training*. ICCV 2023.
14. **PagedAttention (vLLM)** — Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP 2023.
15. **RadixAttention (SGLang)** — Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., Barrett, C., & Sheng, Y. (2024). *SGLang: Efficient Execution of Structured Language Model Programs*. NeurIPS 2024.
16. **Multi-Head Latent Attention (MLA) & Auxiliary-Loss-Free MoE Routing** — DeepSeek-AI (2024). *DeepSeek-V2* & *DeepSeek-V3 Technical Report*.
17. **Plato's Key** — Coined by Stanford Hazy Research; referenced solely as an external research technique compatible with the opt-in residual seam.
18. **Four-Valued Logic (Belnap Lattice)** — Belnap, N. D. (1977). *A Useful Four-Valued Logic*. In *Modern Uses of Multiple-Valued Logic*, Reidel.
19. **Dependency-Directed Backtracking & Nogood Caching** — Stallman, R. M., & Sussman, G. J. (1977). *Forward Reasoning and Dependency-Directed Backtracking in a System for Computer-Aided Circuit Analysis*. *Artificial Intelligence*, 9(2):135–196; Marques-Silva, J. P., & Sakallah, K. A. (1999). *GRASP: A Search Algorithm for Propositional Satisfiability*. *IEEE Trans. Computers*, 48(5):506–521.
20. **2-Bit 4-State Saturating Branch Prediction & History Tables** — Smith, J. E. (1981). *A Study of Branch Prediction Strategies*. ISCA 1981; Yeh, T.-Y., & Patt, Y. N. (1991). *Two-Level Adaptive Training Branch Prediction*. MICRO-24.
21. **Lossless Speculative Decoding & Rejection Sampling** — Leviathan, Y., Kalman, M., & Matias, Y. (2023). *Fast Inference from Transformers via Speculative Decoding*. ICML 2023; Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., & Jumper, J. (2023). *Accelerating Large Language Model Decoding with Speculative Sampling* (arXiv:2302.01318).
22. **Prompt/Suffix N-Gram Drafting & Adaptive Speculation Length** — Saxena, A. (2023). *Prompt Lookup Decoding*; He, Z. et al. (2023). *REST: Retrieval-Based Speculative Decoding*; Huang, K. et al. (2024/2025). *SpecDec++: Boosting Speculative Decoding via Adaptive Candidate Lengths*; Mamou, J. et al. (2024). *Accelerating Speculative Decoding using Dynamic Speculation Length (DISCO)*; Zhang, Y. et al. (2025). *Draft Model Knows When to Stop: Self-Verification Length Policy for Long-Context Speculative Decoding (SVIP)*, EMNLP 2025.
