# MEGAN Explanation Loss: Code Archaeology Report

## Executive Summary

The explanation loss in MEGAN contains significant dead code and abandoned experimental branches. The most critical finding is at **lines 1437-1438** where a learned node transformation is computed and then **immediately overwritten** with a constant. This suggests an experimental direction was tried and failed. Additional findings reveal abandoned loss formulations, unused parameters, and asymmetric code paths between node and edge explanations.

---

## Finding 1: Learned Transformation → Constant Override (Lines 1437-1438)

**Location:** `training_explanation()` method, node-level branch

```python
# Line 1437: Compute learned transformation
node_transformed = F.sigmoid(self.lay_transform_2(self.lay_transform_1(data.x).relu())) + self.importance_offset

# Line 1438: IMMEDIATELY OVERRIDE with constant
node_transformed = self.importance_offset * torch.ones_like(node_transformed, device=self.device)

# Line 1439: Multiply by actual importance
node_transformed = node_transformed * node_importance
```

**What Was Tried:**
- A learned neural network (`lay_transform_1` → ReLU → `lay_transform_2` → Sigmoid) was used to transform node features into importance-like values
- The idea appears to be: learn a per-node importance score from raw features, add an offset, then multiply by the attention-based importance
- This would create a hybrid explanation: learned feature-importance × attention-based importance

**Why It Was Abandoned:**
- Line 1438 replaces the entire learned transformation with a constant
- The result becomes: `importance_offset * ones * node_importance = constant_scaling_factor * node_importance`
- **This removes the learned component entirely** — the neural networks `lay_transform_1` and `lay_transform_2` are computed but never used for the actual loss
- Likely outcome: The learned transformation didn't improve explanation quality, may have added noise, or caused optimization instability

**Current State:**
- The transformation layers are still initialized (lines 386-395) and forward-passed (line 1437)
- But the output is discarded (line 1438)
- Dead parameters being optimized for nothing (wasted computation)

**Recommendation:**
- Remove lines 1437 and the unused layers `lay_transform_1/lay_transform_2` entirely if the constant scaling is intentional
- OR restore the learned transformation if the original hypothesis was reasonable

---

## Finding 2: Identical Bug in Edge-Level Branch (Lines 1463-1465)

**Location:** `training_explanation()` method, edge-level branch

```python
# Line 1464: Compute learned transformation with additional offset manipulation
edge_transformed = F.sigmoid(self.lay_transform_2(self.lay_transform_1(edge_input).relu()) - 5) + self.importance_offset

# Line 1465: IMMEDIATELY OVERRIDE with constant
edge_transformed = torch.ones_like(edge_transformed, device=self.device) * self.importance_offset

# Line 1466: Multiply by actual importance
edge_transformed = edge_transformed * edge_importance
```

**Same Pattern:**
- Learned transformation computed and discarded
- Interesting detail: line 1464 subtracts 5 before sigmoid (why shift by 5?)
- Final result is again just: `importance_offset * ones * edge_importance`

---

## Finding 3: Abandoned Loss Formulations (Lines 1479-1507)

**Location:** Regression branch explanation loss computation

### Original Approach (Abandoned)
The code comment at line 1479-1482 explicitly documents the deviation:

> "In the original [MEGAN implementation] the explanation co-training loss for regression tasks is again an MSE loss that tries to interpolate the exact ground truth value from the pooled mask. However, it turns out that casting this into a classification problem and using BCE loss works better (cleaner explanation masks)."

**Abandoned MSE Approach:**
- Original MEGAN: tried to directly regress pooled importance → ground truth target value using MSE
- Intuition: explanation masks should reconstruct the exact prediction

**Current BCE Approach:**
```python
# Lines 1486-1502
regression_lo = torch.quantile(out_true, 0.5 - self.regression_margin)
regression_hi = torch.quantile(out_true, 0.5 + self.regression_margin)

values_true = torch.cat([
    out_true < regression_lo,      # Is sample below lower quantile?
    out_true > regression_hi,      # Is sample above upper quantile?
], axis=1).float()

values_pred = torch.tanh(0.1 * pooled_importance)
values_true = values_true * 0.9    # Scale targets to avoid saturation
loss_expl += F.binary_cross_entropy(values_pred, values_true)
```

**Why the Change?**
- MSE loss: tried to make explanations reconstruct exact continuous values
- BCE loss: treats it as binary classification — "is this important for high/low predictions?"
- Result: BCE produces "cleaner" (more sparse, more interpretable) explanation masks
- Trade-off: Loss of fine-grained regression target → gain in explanation clarity

### Commented-Out Asymmetric Loss (Lines 1506-1507)
```python
#loss_expl = asym_binary_cross_entropy(values_pred, values_true)
#loss_expl += F.binary_cross_entropy(values_pred_, values_true_)
```

**What Was Tried:**
- Asymmetric BCE with unknown weighting (no implementation visible, may have been in a different file)
- Edge-level loss: additional BCE term using `edge_importance` predictions

**Why Abandoned:**
- Asymmetric BCE not used anywhere else
- Edge-level loss term commented out
- Likely: asymmetry didn't help, edge-level supervision wasn't effective

---

## Finding 4: Unused `regression_reference` Parameter

**Location:** Parameter definition, usage mismatch

### Current State:
```python
# Lines 235-236: Parameter defined
regression_reference: float = 0.0,
regression_margin: float = 0.0,

# Line 591-594: Stored as non-trainable parameter
self.regression_reference = torch.nn.Parameter(
    torch.zeros((final_units[-1], )),
    requires_grad=False,
)

# Lines 930-933: Updated during training (running mean)
self.running_mean += (batch_mean - self.running_mean) * (batch_size_ / self.n_samples)
self.regression_reference.data.copy_(self.running_mean)

# Line 881: Used in forward pass
if self.prediction_mode == 'regression':
    output += self.regression_reference
```

### But In Explanation Loss (Lines 1490-1493):
```python
# COMMENTED OUT: The original regression_reference-based approach
# (out_true < (regression_reference - self.regression_margin)),
# (out_true > (regression_reference + self.regression_margin)),

# ACTUAL: Uses dynamic median-based quantiles
regression_lo = torch.quantile(out_true, 0.5 - self.regression_margin)
regression_hi = torch.quantile(out_true, 0.5 + self.regression_margin)
```

**The Mismatch:**
1. `regression_reference` is computed and maintained for the main prediction task
2. In explanation loss, it's completely ignored
3. Instead, a batch-wise median-based quantile split is used
4. The commented lines suggest `regression_reference` was originally used for explanation splits

**What Was Tried:**
- Use a global running mean (regression_reference) to define the binary classification threshold
- This would be consistent across all batches and training time

**Why Abandoned:**
- Dynamic per-batch quantiles may be more robust to data distribution shifts
- Global reference might become stale or not adapt to new data
- Per-batch approach: always splits at median, no hyperparameter coupling

**Issue:** `regression_reference` is still computed and updated but serves no role in explanations — potential source of confusion

---

## Finding 5: Unused Edge-Level Explanation Loss (Lines 1504-1507)

**Location:** Regression explanation loss, after node-level loss

```python
# Lines 1504-1505: Edge importance computed and targets prepared
values_pred_ = info['edge_importance']
values_true_ = values_true[data.batch[data.edge_index[0]]]

# Lines 1506-1507: Both attempts commented out
#loss_expl = asym_binary_cross_entropy(values_pred, values_true)
#loss_expl += F.binary_cross_entropy(values_pred_, values_true_)
```

**What Was Tried:**
- Add edge-level supervision to the explanation loss
- Make edge importance masks also predict the binary classification targets
- Two variants: (1) asymmetric BCE, (2) standard BCE

**Why Abandoned:**
- Neither version is active in current code
- Edge importance may not be strong signal for downstream predictions (mostly node aggregations matter)
- Additional loss term may destabilize or dilute the learning signal
- Edge explanations might be secondary to node explanations in this architecture

**Note:** Interestingly, edge-level importance is computed (info['edge_importance']), but never constrained by explanation loss — it may be evolving arbitrarily during training

---

## Finding 6: Asymmetric Parameter in Edge Transformation (Line 1464)

**Location:** Edge transformation computation

```python
edge_transformed = F.sigmoid(self.lay_transform_2(self.lay_transform_1(edge_input).relu()) - 5) + self.importance_offset
```

**Why the `-5` offset?**
- Sigmoid(x - 5) ≈ sigmoid(-5) ≈ 0.0067 (almost always near 0)
- This looks like a deliberate dead zone or initialization artifact
- Possible intent: make the network start near zero importance, then learn to increase
- Or: artifact left from debugging/experimentation

**Current Impact:** None — overwritten on line 1465 anyway

---

## Finding 7: The `importance_offset` Confusion

**Location:** Multiple inconsistent usages

### Purpose (Per Docstring, line 184-187):
> "influences the behavior of the explanation co-training procedure. Lower values tend to produce more focused explanations, while higher values may result in more expansive explanations."

### Actual Usage:

**In training_explanation (lines 1438, 1465):**
- Used as a **constant scaling factor** for the importance masks
- `node_transformed = importance_offset * torch.ones(...)` — literally just a constant multiplier

**In _predict_approximate (lines 1561, 1575):**
- Used as a **multiplicative scaling** of normalized importance scores
- `node_importance *= self.importance_offset` — scales the importance magnitudes

**Discrepancy:**
- In training: `importance_offset` is the final output (multiplicative on ones)
- In inference: `importance_offset` is applied after computing actual importance masks
- Semantically different: constant vs. scaled importance

**Issue:** The importance_offset parameter has two different effects depending on the code path, making its purpose unclear and hard to tune

---

## Summary Table: Dead Code Inventory

| Location | Type | Status | Reason Abandoned |
|----------|------|--------|------------------|
| Lines 1437-1438 (node) | Learned transformation | Dead | Likely noise; constant scaling superior |
| Lines 1464-1465 (edge) | Learned transformation | Dead | Same as node; edge supervision weak |
| Lines 1490-1491 | Regression reference split | Commented | Dynamic quantiles more adaptive |
| Lines 1506-1507 | Edge loss term (BCE) | Commented | Edge explanations not strong signal |
| Lines 1506 | Asymmetric BCE variant | Commented | Not implemented/effective |
| Line 1464 `-5` offset | Edge sigmoid shift | Dead | Overwritten immediately |

---

## Implications for Future Work

1. **Learned Transformations:** The attempted learned importance feature transformations failed. Any future feature importance methods should be validated on proper train/val split first.

2. **Loss Landscape:** The MSE→BCE switch suggests explanation quality is not about reconstruction accuracy but about sparsity/interpretability. Focus on that.

3. **Edge Explanations:** Currently not constrained by loss. Edge importance may need different training signal (e.g., adversarial loss, or separate encoder).

4. **Parameter Tuning:** `importance_offset` is poorly specified. Consider renaming or splitting into separate node/edge parameters.

5. **Cleanup Opportunity:** Removing ~10 lines of dead code would clarify the actual explanation training procedure.

---

## Code Cleanliness Recommendations

1. Delete or repurpose `lay_transform_1`, `lay_transform_2`
2. Clarify `importance_offset` semantics (consider separate parameters for node vs. edge, or remove if truly just a constant)
3. Consider restoring edge-level loss with better design (separate optimizer, different weighting)
4. Document why MSE was abandoned in comparison to BCE in the code
5. Either use `regression_reference` in explanations or remove it entirely
