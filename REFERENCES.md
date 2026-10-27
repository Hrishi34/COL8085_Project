# What we can cite for the quantization (and what we must not claim)

Checked on 2026-10-26: I downloaded and read the relevant parts of FQ-BERT, I-BERT, Jacob et al., Wu et al.,
Krishnamoorthi and Softermax, and compared each statement with our code (`bert_tiny_int/ptq.py`, `int_ref.py`,
`SPEC.md`). Authors/venues/pages come from the search results listed under "Sources". NN-LUT and Q8BERT: I
verified the venue and the abstract-level claim only, not the full text.

## 1. The most important correction

The sentence "we took ideas from FQ-BERT for symmetric quantization and the **LUT approach for softmax**" is
**half right**:

- Symmetric quantization: correct, FQ-BERT does that (and so do I-BERT, Wu et al. and Krishnamoorthi, see below).
- LUT softmax: **not what our design does.** FQ-BERT computes `exp` with a 256-entry lookup table after subtracting
  the row maximum. Our softmax has **no table**: it follows **I-BERT**: subtract the row max, split
  x = -z*ln2 + p, evaluate exp(p) with a second-order polynomial, shift right by z (`SPEC.md`, `softmax_row`).
  Our only lookup tables are GELU and tanh (255 entries each).

A report that says "LUT softmax" would contradict the code a grader reads. Say instead: softmax follows I-BERT;
GELU/tanh use lookup tables (FQ-BERT is a fair citation for "lookup tables for non-linear functions on FPGA", not for
our softmax). If you really want a LUT softmax, it is a design change (new exp unit, new bit-exact reference, re-run
all checks); I have not done it.

## 2. Element by element: source, what the paper says, what we do

| our design element | cite | what the paper actually says (checked) | our status |
|---|---|---|---|
| symmetric INT8, no zero-point, static scales, range -127..127 | I-BERT sec. 3.1; FQ-BERT sec. II-A; Wu et al.; Krishnamoorthi sec. 2.2 | I-BERT: "uniform symmetric quantization", "static quantization where all the scaling factors S are fixed". FQ-BERT: symmetric "because symmetric quantization is more hardware friendly for the lack of zero-point". Wu et al.: int8 range [-127,127] | same |
| weights: one scale per output channel; activations: one scale per tensor | Krishnamoorthi (recommendations); Wu et al. (weight-quantization experiments) | "per-channel quantization of weights and per-layer quantization of activations"; Wu: "per-channel (per-column for linear layers)" max calibration for weights | same |
| INT32 bias at scale S_in x S_w, INT32 accumulator | Jacob et al. sec. 2.4; FQ-BERT sec. II-B | Jacob: bias is int32, zero-point 0, scale S1*S2. FQ-BERT: "quantize all the biases to 32-bit integers", s_bias = s_a x s_w | same |
| rescale = integer multiplier M and a rounding shift (`rq`) | Jacob et al. sec. 2.2 | M = S1*S2/S3 written as 2^-n * M0 with M0 in [0.5,1) as a fixed-point multiplier, plus a rounding bit-shift. (FQ-BERT: a 32-bit integer scale factor) | adapted: our M is 24-bit unsigned with its top bit set (the same as M0 in [0.5,1)), one M per output channel, one shift per layer; round half up. Per-channel M and the 24-bit width are our choices |
| activation ranges from the 99.99th percentile of abs(x) on 2000 training sentences | Wu et al. (activation calibration, their Table 5) | percentile calibration (99.9% ... 99.9999%); for BERT-large max calibration gives 85.92 vs 91.01 fp32, 99.99% gives 89.59, 99.999% gives 90.20 | adopted from them. **Caveat:** our own sweep (`results.txt`) shows BERT-tiny is not sensitive: max 83.60%, 99.999% 83.26%, 99.99% 83.49%, 99.9% 83.26% (all within the +-1.3 point noise of 872 sentences), and only 99.5% hurts (82.34%). So say "following Wu et al.", not "we found 99.99% best" |
| softmax: subtract max, x = -z ln2 + p, exp(p) by a quadratic, shift by z | I-BERT sec. 3.5, Eq. 11-14, Alg. 1 and 3 | exactly this; polynomial L(p) = 0.3585 (p + 1.353)^2 + 0.344, "largest gap ... only 1.9e-3"; constants q_b = floor(b/S), q_c = floor(c/(a S^2)); "we avoid look up tables" | same method. Our constants a = 0.35815, b = 1.3537, c = 0.3437 (I-BERT prints 0.3585, 1.353, 0.344); our integer constants use I-BERT's formulas q_b = floor(b/S), q_c = floor(c/(a S^2)), giving 346 and 62895 for S = 2^-8 (`params.vh`). Our measured polynomial error on (-ln2, 0] is 0.0019, matching their 1.9e-3 |
| softmax output: 8-bit probabilities | FQ-BERT sec. II-B | "we also quantize the numerator and output of softmax module" to 8 bits | similar. The way we get there (one reciprocal 2^40/sum, then multiply) is ours; I-BERT divides directly |
| integer LayerNorm: integer mean and variance, integer square root, divide | I-BERT sec. 3.6, Alg. 4 | integer-only LayerNorm with an iterative (Newton) integer square root | same structure. We compute the same floor(sqrt) with a fixed 21-step bit-by-bit method instead of Newton (fixed latency). The per-channel gamma/beta folded into one multiplier is ours |
| GELU and tanh as 255-entry lookup tables | none needed | an 8-bit input has only 255 values, so the table is exact. I-BERT instead approximates GELU with a polynomial (i-GELU) and says it avoids tables; FQ-BERT uses a table for softmax exp | our own choice. Related background for "tables for non-linear functions": FQ-BERT, NN-LUT (DAC 2022, piecewise-linear tables, aimed at higher-precision inputs) |
| INT16 for residual sums and the LayerNorm input | none | I-BERT keeps non-linear ops in INT32 | our own choice. Do not attribute it |
| fully integer data path, no floating point in inference | I-BERT; FQ-BERT | both aim at this ("integer-only", "fully quantized") | same goal |
| embedding and task layers outside the accelerator | FQ-BERT sec. III-A | embedding and task-specific layers are "completed on CPU, and the results are sent to FPGA" because their compute is small but memory is large | precedent only: our hardware does the embedding itself. Useful if we ever move the word-table lookup to software (see `GUIDE.md` sec. 7) |

## 3. Suggested wording (accurate to the code as of today)

> We quantize BERT-tiny to INT8 with symmetric, zero-point-free scales: per-output-channel for weights and one
> static scale per tensor for activations [Krishnamoorthi 2018; Wu et al. 2020; Kim et al. 2021; Liu et al. 2021].
> Biases are INT32 at scale S_in*S_w and every layer output is rescaled with an integer multiplier and a rounding
> shift [Jacob et al. 2018]. Activation ranges are set at the 99.99th percentile of |x| over 2,000 training sentences,
> following Wu et al. Softmax and LayerNorm are computed with integer arithmetic only, following I-BERT [Kim et al.
> 2021]: row-max subtraction, base-2 range reduction with a second-order polynomial for exp, and an integer square
> root. GELU and tanh are exact 255-entry lookup tables over the INT8 input range. The residual path uses INT16.
> The integer model (INT8 weights and activations) reaches 83.49% on the SST-2 validation set against 83.72% for the
> FP32 model.

## 4. Do not claim

- that our softmax uses a lookup table (it does not);
- that 99.99% was found to be the best percentile (it was adopted; our sweep cannot separate it from max or 99.9%);
- that the INT16 residual path, the per-channel LayerNorm constants or the 24-bit multiplier come from a paper;
- that we reproduce a paper's numbers (their models are BERT-base/large or RoBERTa; ours is BERT-tiny);
- that our model was quantization-aware trained (it is post-training quantization of a published checkpoint).

## 5. Related work, available to mention but not used for any of our choices

- **Softermax** (DAC 2021): hardware softmax using base replacement (2^x instead of e^x), low precision, and online
  normalization. We do none of those; fair to cite as an alternative softmax design for hardware.
- **NN-LUT** (DAC 2022): lookup-table approximation of GELU, LayerNorm and softmax.
- **Q8BERT** (EMC2 workshop at NeurIPS 2019, a workshop, not a main conference): 8-bit BERT with quantization-aware
  fine-tuning. We use post-training quantization instead.
- FQ-BERT's 4-bit weights and bit-split processing elements: we use 8-bit weights.

## 6. Reference list (verified metadata)

1. Z. Liu, G. Li, J. Cheng. *Hardware Acceleration of Fully Quantized BERT for Efficient Natural Language
   Processing.* DATE 2021. arXiv:2103.02800.
2. S. Kim, A. Gholami, Z. Yao, M. W. Mahoney, K. Keutzer. *I-BERT: Integer-only BERT Quantization.* ICML 2021
   (PMLR 139, pp. 5506-5518). arXiv:2101.01321.
3. B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, D. Kalenichenko. *Quantization and Training of
   Neural Networks for Efficient Integer-Arithmetic-Only Inference.* CVPR 2018, pp. 2704-2713.
   doi:10.1109/CVPR.2018.00286. arXiv:1712.05877.
4. H. Wu, P. Judd, X. Zhang, M. Isaev, P. Micikevicius. *Integer Quantization for Deep Learning Inference:
   Principles and Empirical Evaluation.* arXiv:2004.09602, 2020 (preprint; I did not find a conference version).
5. R. Krishnamoorthi. *Quantizing deep convolutional networks for efficient inference: A whitepaper.*
   arXiv:1806.08342, 2018 (whitepaper, not peer-reviewed).
6. J. R. Stevens, R. Venkatesan, S. Dai, B. Khailany, A. Raghunathan. *Softermax: Hardware/Software Co-Design of an
   Efficient Softmax for Transformers.* DAC 2021. arXiv:2103.09301.
7. J. Yu, J. Park, S. Park, M. Kim, S. Lee, D. H. Lee, J. Choi. *NN-LUT: Neural Approximation of Non-Linear
   Operations for Efficient Transformer Inference.* DAC 2022. doi:10.1145/3489517.3530505. arXiv:2112.02191.
8. O. Zafrir, G. Boudoukh, P. Izsak, M. Wasserblat. *Q8BERT: Quantized 8Bit BERT.* 5th Workshop on Energy Efficient
   Machine Learning and Cognitive Computing (EMC2) at NeurIPS 2019. doi:10.1109/EMC2-NIPS53020.2019.00016.
   arXiv:1910.06188.
9. J. Devlin, M.-W. Chang, K. Lee, K. Toutanova. *BERT: Pre-training of Deep Bidirectional Transformers for Language
   Understanding.* NAACL-HLT 2019, pp. 4171-4186. doi:10.18653/v1/N19-1423.
10. I. Turc, M.-W. Chang, K. Lee, K. Toutanova. *Well-Read Students Learn Better: On the Importance of Pre-training
    Compact Models.* arXiv:1908.08962, 2019 (the miniature BERT family; our checkpoint is a fine-tune of
    `google/bert_uncased_L-2_H-128_A-2`).
11. R. Socher et al. *Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank.* EMNLP 2013,
    pp. 1631-1642 (the SST dataset; SST-2 is its binary version, used through the GLUE benchmark).
12. Model: `gokuls/BERT-tiny-sst2` on HuggingFace, apache-2.0, "a fine-tuned version of
    google/bert_uncased_L-2_H-128_A-2 on the glue dataset", self-reported accuracy 0.8372. The card names no author or
    organization and does not state which GLUE task; we measured 83.72% on the 872-sentence SST-2 validation set.

Sources used for the checks: arxiv.org/abs/2103.02800, 2101.01321, 1712.05877, 2004.09602, 1806.08342, 2103.09301,
2112.02191, 1910.06188, 1908.08962; mlanthology.org (I-BERT pages); openaccess.thecvf.com (Jacob et al.);
aclanthology.org (D13-1170, N19-1423); huggingface.co/gokuls/BERT-tiny-sst2.
