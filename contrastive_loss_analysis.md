# MEGAN Contrastive Loss Analysis & Alternative Suggestions

## Current Implementation Summary

The MEGAN model implements a **SimCLR-style contrastive loss** for learning explanation channel embeddings (lines 1094-1294 in `megan.py`). Key characteristics:

### Architecture
- **Framework**: SimCLR with explicit positive/negative pairs
- **Positive Samples**: Data augmentation by adding Gaussian noise to importance-weighted node/edge features (std=0.2), masking unexplained regions
- **Negative Samples**: All other samples in the batch (standard in-batch negatives)
- **Projection Head**: Per-channel MLPs projecting embeddings to `contrastive_units` (default 1028) dimensions
- **Similarity Metric**: L2-normalized dot product (equivalent to cosine similarity)

### Loss Formulation (Line 1289)
```
loss = l_pos + 0.25 * l_neg
```
Where:
- `l_pos = (1.0 - (c * eye))^2` — maximizes diagonal (self-similarity)
- `l_neg = max(0, c * (1 - eye))^2` — suppresses off-diagonal positive values

### Hyperparameters
| Parameter | Purpose |
|-----------|---------|
| `contrastive_factor` | Loss scaling weight |
| `contrastive_noise` | Gaussian noise std in augmentation (default 0.1) |
| `contrastive_temp` | Temperature scaling (default 1.0) |
| `contrastive_beta` | Hard negative mining factor (lines 1271-1272) |
| `contrastive_tau` | Reweighting factor for negatives (line 1274) |
| `contrastive_units` | Projection head output dimension (default 1028) |

---

## Critical Evaluation

### Strengths
1. **Per-Channel Independence**: Separate projection heads for each explanation channel is sensible—prevents channel collapse
2. **Principled Augmentation**: Noise-based masking of unexplained regions is theoretically motivated (preserve explained information)
3. **Symmetric Architecture**: Treats augmented views symmetrically (both directions)

### Weaknesses & Concerns

#### 1. **Conceptual Mismatch: SimCLR for Graph Explanations**
- **Issue**: SimCLR assumes large batch sizes (256+) with high-quality negatives. MEGAN uses only batch negatives; molecular graph batches are often small (32-64)
- **Problem**: With small batches, negatives are weak. In-batch negatives may not be sufficiently dissimilar (two similar molecules → similar explanations)
- **Symptom**: The code still computes hard negative mining (`beta`, `tau`) but this debiasing (lines 1271-1276) is largely **overwritten** at line 1276: `Neg = sim_neg_exp.sum(dim=-1)`, discarding the prior reweighting

#### 2. **Collapse Risk & Mode Coverage**
- **Issue**: SimCLR relies on batch diversity. Explanation channel embeddings may collapse to a single mode (all channels produce similar representations)
- **Current Safeguard**: Only the asymmetric loss weight (0.25 on negatives) and per-channel projections; **no explicit collapse prevention**
- **Missing**: No variance or uniformity constraint (unlike VICReg/Barlow Twins)

#### 3. **Confusing Loss Formulation**
- **Lines 1271-1276**: Code computes hard-negative-mined denominator but immediately **overwrites** it with simple sum
  - `imp` and `reweight_neg` are computed but discarded
  - `Neg` variable is reassigned without using the reweighted result
  - Lines 1251-1263: Multiple positive terms (`sim_pos_1`, `sim_pos_2`, `sim_pos`) are summed but not clearly weighted
  - **Signal**: This suggests the loss is not finalized; hard negative mining may be incomplete/incorrect

#### 4. **Asymmetric Loss Weighting**
- `l_pos + 0.25 * l_neg` — why 0.25?
  - Makes negatives 4× less important than positives
  - Could be intentional (prioritize within-channel structure), but **not documented**
  - Alternative: Why not `l_pos + l_neg` or a learnable weight?

#### 5. **Temperature Scaling Under-utilized**
- `contrastive_temp` is set but SimCLR typically uses `τ ≈ 0.07` for strong contrast
- Default of 1.0 is very high → flatter similarity distribution → weaker contrastive signal
- Never ablated or tuned in visible experiments

#### 6. **Batch Size Sensitivity**
- SimCLR is known to be sensitive to batch size (more negatives = better)
- No explicit handling for variable batch sizes or epoch-wise batch diversity
- In-batch negatives may be correlated over epochs if data order is fixed

#### 7. **Gradient Flow for Importance Maps**
- Line 1189, 1200: `stop_importance_grad=False` — importance gradients flow through augmented forward passes
- This couples explanation learning with contrastive loss; may create unstable feedback loops
- Alternative: Should importance be fixed during contrastive training?

---

## 3-5 Concrete Alternative Suggestions

### **1. Replace SimCLR with VICReg (Variance-Invariance-Covariance Regularization)**

**Rationale**: VICReg solves collapse without negatives, making it **ideal for small-batch settings**. Particularly suited for explanation embeddings where batch diversity is limited.

**Key Insight**:
- VICReg loss = `inv_loss + λ*var_loss + μ*cov_loss`
- Invariance: close positive pairs (existing l_pos)
- Variance: encourage spread in embedding space (prevents collapse)
- Covariance: decorrelate channels (different channels → different embeddings)

**How it Fits MEGAN**:
- Remove dependence on batch negatives (solve small-batch problem)
- Per-channel variance term naturally prevents multi-channel collapse
- Covariance term enforces channel diversity without explicit per-channel projections
- Typically `λ=25, μ=25` but tune based on embedding_dim and num_channels

**Expected Benefit**: More stable learning, better generalization to smaller batches, no hard-negative-mining complexity.

---

### **2. Adopt Barlow Twins (Redundancy Reduction Criterion)**

**Rationale**: Barlow Twins is a non-contrastive approach that **decorrelates embedding dimensions** across channels, eliminating collapse risk and in-batch negative requirements.

**Key Insight**:
- Loss = sum of off-diagonal Pearson correlation matrix (want correlations → 0)
- Diagonal terms should be near 1 (invariance)
- No explicit negative pairs needed

**How it Fits MEGAN**:
- Compute channel-wise correlation matrix of explanation embeddings
- Penalize correlation between channels (encourage channel diversity)
- Simpler than current hard-negative-mining logic
- Directly addresses explanation channel separation

**Expected Benefit**: Cleaner, fewer hyperparameters (`contrastive_beta`, `tau` become unnecessary); better channel interpretability.

---

### **3. Use BYOL/SimSiam Framework (Momentum Encoder + Stop-Gradient)**

**Rationale**: BYOL/SimSiam eliminate the need for negative pairs entirely via a momentum encoder or asymmetric stop-gradient. **Drastically simplifies** the contrastive mechanism.

**Key Insight**:
- Target network (momentum-updated from main network) provides implicit negatives
- Stop-gradient on projections prevents collapse
- No batch statistics needed

**How it Fits MEGAN**:
- Maintain a momentum version of projection_layers (updated as `θ_target ← τ*θ_target + (1-τ)*θ_main`)
- Apply stop-gradient to momentum encoder outputs
- Simpler augmentation strategy (noise alone, no complex masking)

**Expected Benefit**:
- Eliminates small-batch sensitivity entirely
- Simpler code (remove hard negative mining, beta, tau parameters)
- More stable gradients (no negative-pair variance)
- Single epoch per sample (no coordination needed)

---

### **4. Revise Temperature Scheduling & Loss Weighting**

**Rationale**: Current implementation under-specifies temperature and uses unexplained 0.25 weight; systematic tuning could significantly improve performance without architectural changes.

**Specific Changes**:
- **Temperature**: Start with `τ ≈ 0.07-0.1` (not 1.0); schedule cooling over epochs (e.g., `τ(t) = τ_init * exp(-t/schedule)`)
- **Loss Weight**: Replace hardcoded `0.25` with tunable `contrastive_neg_weight` hyperparameter; ablate values {0.1, 0.25, 0.5, 1.0}
- **Channel Normalization**: Ensure positive/negative losses are normalized per-channel to prevent channel-magnitude variance issues

**Expected Benefit**:
- Minimal code change, maximum empirical gain
- Better understanding of contrastive signal strength
- Likely 5-15% loss improvement if temperature tuning alone

---

### **5. Integrate Explicit Channel Uniformity Loss**

**Rationale**: Even with per-channel projections, channels can collapse to similar representations. Add an explicit **inter-channel regularization** term.

**Implementation Idea**:
- Compute channel correlation: `corr_matrix = E[emb_k ⊙ emb_k']` for all k, k'
- Penalize off-diagonal terms: `L_uniform = sum_{k≠k'} corr_matrix[k,k']^2`
- Scale and add to total loss

**Why It Works**:
- Directly enforces that different explanation channels produce different embeddings
- Complements the existing per-channel projection architecture
- Prevents channel redundancy without requiring full momentum encoding

**Expected Benefit**:
- Improved channel interpretability
- More effective explanation diversity
- Can be implemented as auxiliary loss with minimal architectural change

---

## Summary Table: Recommendation Ranking

| Approach | Complexity | Impact | Batch-Sensitivity | Code Change |
|----------|-----------|--------|-------------------|-------------|
| **VICReg** | Medium | High | Low | Medium (~200 lines) |
| **Barlow Twins** | Low | High | None | Medium (~150 lines) |
| **BYOL/SimSiam** | Medium-High | Very High | None | High (~300 lines) |
| **Temp/Weight Tuning** | Low | Medium | Unchanged | Minimal |
| **Channel Uniformity** | Low | Medium | Unchanged | Low (~50 lines) |

---

## Key Findings

1. **Current loss has implementation inconsistencies**: Hard negative mining code is overwritten; unclear loss design.
2. **Small-batch sensitivity is unaddressed**: SimCLR assumptions don't hold for typical molecular graph batch sizes.
3. **Collapse risk is moderate**: Per-channel projections help, but no explicit variance/covariance constraints.
4. **Highest-ROI changes**: (1) VICReg replacement or (2) Barlow Twins (simplify + stabilize), then (3) temperature tuning.

---

## Recommendation

**Start with Option 2 (Barlow Twins)** as a **drop-in replacement**:
- Simplest conceptually (redundancy reduction is intuitive for explanations)
- Eliminates all negative-pair complexity
- Decouples batch size from performance
- Minimal hyperparameter overhead
- Clear gradient flow (no overwriting or unused variables)

Then ablate **Option 4 (temperature tuning)** as a complementary fix. If results plateau, consider **Option 1 (VICReg)** for additional variance regularization.
