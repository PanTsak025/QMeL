# QMeL on CIC-IoT-2023: experiment log (what we did, how, why, and what it means)

This document records every test of the study in the order we ran it. Each step answers four questions:
**What did we run? Why? What came out? What does it mean for the research question?**

It is written for learning. Section 1 explains every concept used later, so read it first if a term is unclear.

---

## 0. The research question

> **Does training the quantum feature map with Quantum Metric Learning (QMeL) before a Variational Quantum Classifier (VQC) make binary attack detection better than the same VQC without QMeL?**
> **And what happens if we use QMeL with no trainable circuit at all (just measure overlaps)?**

It was tested on CIC-IoT-2023, one attack family against benign traffic at a time, in exact (noise-free) simulation.

**Short answer at the end of the study:**
- QMeL makes the VQC better than a **fixed** encoding.
- It is **not** better than training the same feature map directly on the classification task.
- The one setting where "QMeL alone" looked better **did not survive** removing two testbed features or shrinking its memory.
- Classical random forest stayed about 0.15 macro-F1 ahead.

The details and the reasons follow.

---

## 1. Concepts you need (glossary)

### Data and evaluation
| Term | Meaning |
|---|---|
| **Family** | Group of attack labels: Benign, DDoS, DoS, Mirai, Recon, Spoofing, BruteForce, Web (34 labels → 8 families). |
| **Train / validation / test** | Train: fit models. Validation: choose settings and checkpoints. Test: report only, never used for decisions. |
| **Leakage** | Information from the test set reaching training, e.g. identical rows in both. It inflates scores. |
| **Shortcut feature** | A feature that separates the classes because of *how the dataset was built*, not because of attack behaviour (e.g. `Number` = packet-window size; `Time_To_Live`; `HTTPS` in this testbed). |
| **Macro-F1** | The average of the F1-scores of both classes. It punishes a model that ignores one class. Our main metric (as in your paper). |
| **ROC-AUC** | How well the model's *score* ranks attacks above benign traffic, over **all** thresholds. Macro-F1 depends on one threshold. **If macro-F1 rises but ROC-AUC doesn't, only the threshold moved, not the detection ability.** |
| **Recall (DR) / FPR** | Detection rate (share of attacks caught) / false-alarm rate (share of benign traffic flagged). |
| **Seed** | The random number that fixes the training sample, initialisation and so on. Repeating with several seeds shows how much results vary by chance. |
| **Paired comparison** | Two models compared *on the same seed* (same data, same start). The difference per seed removes most of the noise. |
| **Wilcoxon signed-rank test** | Tests whether paired differences are systematically above or below 0. p < 0.05 means "unlikely to be chance". **With n pairs, the smallest possible p is 2/2ⁿ:** 5 seeds → 0.0625 (can never be "significant"), 7 → 0.0156, 10 → 0.002. |
| **Holm correction** | When you run many tests, some look significant by chance. Holm raises the p-values to keep the overall false-positive rate at 5%. |
| **Exploratory vs confirmatory** | Exploratory = a pattern found while looking at results. Confirmatory = the hypothesis was fixed in advance and tested on new seeds. Only confirmatory results count as findings (your paper's rule). |

### Quantum side
| Term | Meaning |
|---|---|
| **Qubits = features** | One feature per qubit, so 4 qubits = 4 features. |
| **Angle encoding** | Each feature becomes a rotation angle: x → RX(x) on its qubit. This is the fixed, untrained feature map ("no QMeL"). |
| **Feature map / embedding** | The circuit that turns a data row x into a quantum state \|x⟩. |
| **Overlap / fidelity** | Similarity of two states: \|⟨x\|x'⟩\|² ∈ [0, 1]. 1 = identical, 0 = orthogonal (completely different). |
| **ρ (rho), σ (sigma)** | The average state of the attack class and of the benign class. |
| **Purity tr(ρ²), tr(σ²)** | Average overlap *inside* a class. High = the class is a **tight** cluster. |
| **Class overlap tr(ρσ)** | Average overlap *between* classes. Low = the classes are **separated**. |
| **D_hs** | Hilbert–Schmidt distance = tr(ρ²) + tr(σ²) − 2·tr(ρσ). Large = well separated. |
| **QMeL** | Train the feature map so that D_hs is large, i.e. minimise **C = 1 − ½·D_hs** (Lloyd et al. 2020). |
| **VQC** | Feature map + a trainable circuit (here: StronglyEntanglingLayers) + measuring one qubit (⟨Z₀⟩). The trainable circuit is what normally learns. |
| **Fidelity classifier** | No trainable circuit: f(x) = average overlap with training attacks − average overlap with training benign rows; predict "attack" if f > 0. Lloyd et al.'s optimal readout for D_hs. It needs stored training states ("references"). |
| **End-to-end training** | Train the feature map **and** the VQC together on the classification loss, with no QMeL. It's the key control. |
| **Kernel concentration** | With many qubits, all states become almost orthogonal to each other, so overlaps lose information. |
| **Barren plateau** | Gradients become tiny in larger circuits, so training stalls. |

### The arms (models) compared in the final version
All arms use **the same circuit and the same training rows**; only how the feature map is obtained differs.

| Arm | Feature map | Readout | Role |
|---|---|---|---|
| **[1]** VQC, no QMeL | fixed angle encoding | trainable circuit | the "normal VQC" baseline |
| **[2]** VQC + QMeL | trained by QMeL, then frozen | same trainable circuit | **main test:** [2] vs [1] |
| **[E]** VQC, end-to-end | trained **with** the circuit on the classification loss | same trainable circuit | control: is it the QMeL *objective*, or just *having a trainable map*? |
| **[D]** QMeL + fine-tune | starts from QMeL, then trained end-to-end | same trainable circuit | is QMeL useful as a *starting point*? |
| **[R]** fidelity, no QMeL | fixed angle encoding | fidelity classifier | baseline for [3] |
| **[3]** QMeL alone | trained by QMeL | fidelity classifier, no trained circuit | your second question |
| **[C]** LogReg, RF | same features, same rows | classical | reference (your paper's protocol) |

---

## 2. Preprocessing CIC-IoT-2023 (`preprocessing/prepare_cic_iot_2023.py`)

**Why:** your paper showed that CIC-IoT-2023 is full of duplicates, label conflicts and shortcut features. Without cleaning, any model looks good. We reproduced your paper's protocol exactly so the quantum results could be trusted.

| Stage | What it does | Result | Matches paper? |
|---|---|---|---|
| 1 inventory | Count rows, labels and families | 63 files, 39 features, 34 labels, 45,019,234 rows | ✅ exact |
| 2 dedup | Drop NaN/inf rows; hash every row; keep exact duplicates once; drop vectors that carry >1 label | 991 NaN/inf rows; 24,013,003 duplicates (53.3%); 1,152,528 conflict rows; **19,852,712 clean rows** | ✅ exact (after one fix, below) |
| 3 write | Split by hash: test if hash % 5 = 0, so identical rows can never be on both sides | 15,880,857 train / 3,971,855 test | ✅ exact |
| 4 task | Benign vs one family: 20,000 train candidates + 500 validation + 1,000 fixed test rows per class; clean features; rank features | see below | ✅ same 6 redundant columns, same best stumps |

**The fix in stage 2:** my first version counted every copy of a conflicting vector as a conflict (13.8M). Your paper first removes duplicates within each label and then counts conflicts (1.15M). The clean data was identical either way; only the reported counts changed. I fixed the accounting to match the paper.

**What the audit showed:**
- **Naive random 80/20 splits would leak.** At least 42.7% of test rows would have an exact copy in training (about 50% for DDoS).
- **DDoS and DoS share identical flood records with different labels** (e.g. 168,771 TCP-flood vectors), so no model can separate them reliably.
- **The hash split reproduced your paper's train/test assignment exactly**, so these results are directly comparable to your VQC paper.

**Feature cleaning in stage 4, and why:**
- drop `Number` and `Tot sum` (window-size shortcut);
- set negative IAT to 0;
- drop constant columns and near-duplicates (|Spearman ρ| ≥ 0.999);
- apply log1p where it reduces skew (heavy-tailed counts become usable as angles).

**Two feature rankings, and why both:**
- **`mrmr`:** features chosen by mutual information with the label, skipping near-duplicates. This is *information* about the label, the same as your paper's MI selection.
- **`qmel` (QMeL-greedy):** features chosen one by one to maximise D_hs of the *untrained* angle encoding. This is *quantum separability before any training*.

---

## 3. Choosing the attack family: Mirai is too easy

**What we ran:** the task stage for Mirai vs Benign.

**What came out:**
- With `Number` removed, single features still separate Mirai almost perfectly: `ack_flag_number` ≥ 0.99 macro-F1 alone, `TCP` 0.988, `Header_Length` 0.988.
- With one feature (TCP), the **untrained** encoding already reaches D_hs = 1.59 out of a maximum of 2.

**What it means:** every model reaches about 0.99, so differences between QMeL and no QMeL would be invisible (a **ceiling effect**). We switched to **window-matched families**, where your paper found real differences between models:
- **Spoofing:** hard. The best single feature (`Max`) reaches 0.700, matching your paper's 0.692.
- **Recon:** medium. The best single feature (`HTTPS`) reaches 0.726, against 0.737 in your paper.

---

## 4. Experiment 1: the first runner, where QMeL did not train

**Setup:** Spoofing, 4 qubits, 200 training rows per class, 5 seeds, both feature rankings. The feature map had trainable entangling gates (θ) but **fixed input scales**.

**Result:** QMeL's cost improved by **at most 0.003**. In 2/5 seeds it never moved, so [2] = [1] and [3] = [R]. All differences were noise.

**Two causes I found and fixed:**
1. **θ = 0 has exactly zero gradient.** That's a symmetry of the circuit, so training that starts there cannot move. **Fix:** QMeL starts from a tiny random θ next to the angle encoding.
2. **The circuit couldn't rescale the inputs.** In Lloyd's and Kim's work the main "lever" is a trainable linear layer W in front of the circuit (the *input bandwidth*). Without it, QMeL can only adjust the entanglers, and that barely changes anything. **Fix:** one trainable scale per feature and per data upload, **started exactly at the angle encoding**, so arm [1] is unchanged.

**An important side result about features:**

| Spoofing, 4 qubits, macro-F1 | `qmel` features | `mrmr` features |
|---|---|---|
| VQC, no QMeL | **0.698** | 0.632 |
| RF, same features | 0.713 | **0.879** |

- **The `qmel` features suit smooth quantum models**, but they contain less information (RF only 0.71).
- **The `mrmr` features contain far more** (RF 0.88), but a plain angle encoding cannot use it.

**Meaning:** the `mrmr` features are where a *trainable* encoding has room to help. From here on, the main experiments used `mrmr`.

---

## 5. Experiment 2: with input scaling, QMeL trains

**Setup:** as Experiment 1, with input scaling and full-batch QMeL (all training rows in every step, so less noise).

**Results (5 seeds):**

| | `mrmr` features | `qmel` features |
|---|---|---|
| [2] − [1]: QMeL helps the VQC | +0.022 F1 (4/5), +0.030 AUC | +0.004 (3/5) |
| [3] − [R]: QMeL helps the fidelity classifier | +0.037 F1 (4/5), +0.042 AUC | **+0.084 F1 (5/5), but AUC ±0.000** |

**What we learned:**
- **On the `mrmr` features, QMeL genuinely helps both readouts.** Both F1 and AUC rise.
- **On the `qmel` features, the +0.084 is only a threshold shift.** AUC is unchanged, so detection didn't improve; the classifier simply stopped calling everything benign.
- **The diagnostics already showed the central problem:** tr(ρσ) **rose** while the cost fell. QMeL was making each class tighter, not pushing the classes apart.
- **5 seeds are too few:** a Wilcoxon p can't go below 0.0625.

---

## 6. Experiment 3: confirmation on fresh seeds, plus the end-to-end control [E]

**Why:** Experiment 2 was exploratory (5 seeds). We fixed the hypotheses and reran on **new seeds 5–14**. We also added **[E]** because of a fair objection: "[2] has 26 extra fitted parameters in its feature map. Maybe *any* training of the map helps, and QMeL itself isn't the reason."

**Results (Spoofing, `mrmr`, 4 qubits, 200 rows, 10 fresh seeds):**

| Comparison | macro-F1 | ROC-AUC |
|---|---|---|
| [2] − [1] | **+0.039, 10/10, p = 0.002** | +0.042, 9/10 |
| [2] − [E] | **−0.023, 3/10**, p = 0.037 (not significant after Holm) | −0.025 |
| [3] − [R] | +0.044, 9/10 | **+0.061, 10/10** |

Mean macro-F1: [1] 0.638 · [2] 0.677 · **[E] 0.699** · [3] 0.656 · [R] 0.612 · RF 0.875.

**Meaning:**
- **H1 is confirmed:** QMeL beats the fixed encoding.
- **But end-to-end training of the same map is better still.** The improvement comes from *having a trainable map*, not from the QMeL objective.

---

## 7. Experiment 4: learning curves, does QMeL help when labels are scarce? (H2)

**Why:** metric learning is often argued to be **label-efficient**. If QMeL beats end-to-end training anywhere, it should be with few training rows.

**Setup:** Spoofing and Recon, both rankings, 4 qubits, **10–800 training rows per class**, 10 seeds (280 jobs).

**Results:**
- **Spoofing, `mrmr`:**
  - [2] > [1] at all 7 sizes, and **[3] > [1] at all 7 sizes**: QMeL alone, with no trained circuit, beat the normal VQC.
  - [2] vs [E]: **a tie from 10 to 200 rows**, then [E] better at 400 (p = 0.0098).
- **Recon:** [E] better at almost every size. QMeL did not help the fidelity classifier (0/7).
- **Every quantum model plateaued after about 100 rows**, as in your paper. **RF trained on 10 rows per class (0.68) matched the best quantum model trained on 800.**

**Meaning: H2 is rejected.** QMeL is not more label-efficient than end-to-end training; at best it ties.

**Statistics note:** pooling over 7 sizes gives a minimum p of 0.0156, and after Holm over 5 comparisons the minimum is 0.078. So **"7/7" was the strongest possible result yet could never reach 0.05.** That's why the next sweep added qubit counts (28 configurations).

---

## 8. Experiment 5: more qubits (2, 4, 6, 8), does a trained map scale better? (H4)

**Why:** adding qubits adds features, but also concentration and barren plateaus. A trained map might resist that.

**Setup:** Spoofing and Recon, `mrmr`, 4 qubit counts × 7 sizes × 10 seeds (560 jobs).

**Mean macro-F1, averaged over sizes:**

| | 2 qubits | 4 | 6 | 8 |
|---|---|---|---|---|
| Recon [1] fixed VQC | 0.740 | 0.725 | 0.703 | **0.694 ↓** |
| Recon [2] QMeL VQC | 0.742 | 0.741 | 0.739 | **0.740 flat** |
| Recon [E] end-to-end | 0.747 | **0.761** | 0.753 | 0.738 ↓ |
| Spoofing [1] fixed VQC | 0.621 | 0.617 | 0.656 | 0.656 |
| Spoofing [2] QMeL VQC | **0.661** | **0.653** | 0.651 | 0.639 ↓ |
| Spoofing [E] end-to-end | 0.687 | 0.665 | 0.681 | 0.683 |

**QMeL diagnostics (why it behaves this way):**

| | Qubits | Cost of the fixed encoding | Cost after QMeL | Change in overlap tr(ρσ) |
|---|---|---|---|---|
| Recon | 2 → 8 | 0.820 → 0.915 (concentration ↑) | **≈ 0.73 at every k** | +0.03 → +0.20 |
| Spoofing | 2 → 8 | 0.992 → 0.962 | gain ≈ 0.055 at every k | **−0.115 (separates) → +0.268 (squeezes)** |

**Meaning:**
- **Recon:** concentration hurts the fixed encoding more and more; QMeL undoes it at every size. So the QMeL VQC stays flat and **ties end-to-end at 8 qubits**, where [E] starts to degrade. H4 is supported for Recon.
- **Spoofing:** QMeL helps at 2–4 qubits. At 6–8 it **lowers its cost by squeezing each class while the classes drift together**, and then it stops helping.
- **The key insight:** the Hilbert–Schmidt cost can be lowered either by **separating** the classes or by **tightening** each class, and it can't tell the two apart. In bigger Hilbert spaces the optimiser takes the "tightening" route.
- **Pooled over all 28 configurations, end-to-end beat QMeL in 27/28 (Spoofing) and 24–26/28 (Recon).**

---

## 9. Experiment 6: a better cost, and QMeL as a starting point

**Why:** two ideas to rescue QMeL:
1. **The normalised cost** C = tr(ρσ) / √(tr ρ² · tr σ²). It's scale-free, so tightening alone can't lower it; only real separation can.
2. **[D]:** use QMeL only as the *starting point*, then fine-tune everything end-to-end.

**Setup:** where QMeL failed or tied: Spoofing at 6 and 8 qubits, Recon at 8; 25 / 100 / 400 rows; 10 seeds; Hilbert–Schmidt vs normalised cost.

**Results:**

| | Hilbert–Schmidt cost | Normalised cost |
|---|---|---|
| Overlap change during training | **+0.15 to +0.26** (tightens) | **−0.12 to −0.21** (separates) |
| Effect on the fidelity classifier [3] | — | **+0.02 to +0.10 F1** (Spoofing) |
| Effect on the frozen VQC [2] | — | **−0.02 to −0.14** |
| [D] − [E] | Recon: tie (+0.001); Spoofing: −0.006 | worse |

**Meaning:**
- **The normalised cost really separates the classes**, so the diagnosis in §8 was right.
- **The best geometry depends on the readout.**
  - The **fidelity classifier** compares overlaps, so it wants **separated** classes.
  - The **one-qubit VQC readout** has to push each class to one side of a single measurement, so it wants **tight** classes, even if they overlap.

  This is the clearest scientific finding of the study.
- **[D] (QMeL as a starting point) at best ties end-to-end.** QMeL is not useful as initialisation here.

---

## 10. Experiment 7: QMeL alone vs end-to-end, and the three robustness tests

**The apparent positive result** (Spoofing, 6–8 qubits, seeds 0–9): [3] with the normalised cost beat [E] in **6/6 configurations**, +0.018 F1 and +0.022 AUC (all 60 seed pairs: p ≈ 10⁻⁶; 3/6 configurations significant after Holm).

**Why we didn't accept it straight away:** the normalised cost was designed *after* looking at these data, so the result was exploratory. Three tests followed:

| Test | Question | Result |
|---|---|---|
| **A. Fresh seeds 10–19** | Does it replicate? | At 8 qubits, yes in means: [3] 0.716 / 0.728 vs [E] 0.707 / 0.703. (Paired test on `results/confirm` still to run.) |
| **B. Without `Time_To_Live` and `HTTPS`** | Does it depend on testbed features? | **It mostly disappears:** +0.004 F1 pooled (23/40, p = 0.24). [E] unchanged; [3] lost 0.01–0.02. RF lost only about 0.02 (0.846–0.874). |
| **C. 10 stored states instead of 200** | Is "QMeL alone" a compact expert? | **No:** [3] falls to 0.631 / 0.661, below [E] (0.707 / 0.703) and below the plain VQC. |

**Meaning:** the only apparent QMeL advantage depended on two testbed features and on storing about 200 training states per class. **It's a dataset-shortcut effect, the same mechanism your paper documents**, now showing up in a quantum-vs-quantum comparison.

---

## 11. Summary: hypotheses and verdicts

| Hypothesis | Verdict | Evidence |
|---|---|---|
| **H1** QMeL improves the VQC over the fixed encoding | ✅ (task-dependent) | Spoofing `mrmr` 10/10 seeds; Recon at 4–8 qubits. ✗ Spoofing at 6–8 qubits |
| **H2** QMeL beats end-to-end training with few labels | ❌ | at best a tie (Spoofing, ≤ 200 rows) |
| **H3** QMeL improves the fidelity classifier | ✅ on Spoofing (AUC), ❌ on Recon | §6–8 |
| **H4** trained maps degrade less with more qubits | ✅ Recon, ❌ Spoofing | §8 |
| **H5** QMeL alone (normalised cost) beats end-to-end | ❌ not robust | disappears without TTL/HTTPS or with 10 stored states |

**What is credible:**
- the cleaning and the hash split (they reproduce your paper exactly);
- QMeL > fixed encoding;
- end-to-end ≥ QMeL;
- the "tightening vs separating" behaviour of the cost;
- the readout-dependent geometry;
- the robustness of RF.

**What is not:**
- any claim of a QMeL or quantum *advantage*;
- generalisation beyond this one testbed. **Every result here comes from a single dataset.**

**Limitations:**
- one dataset;
- exact simulation (no shot noise or hardware noise);
- a single circuit family;
- 4–8 features;
- the normalised cost was designed after looking at the data.

---

## 12. What it means for your question, and what we do now

**For the original question ("is VQC with QMeL better than without?"):** yes against a fixed encoding, no against training the same encoding for the task. For detection, train the encoding on the task loss.

**For the second question ("QMeL with no trained circuit?"):**
- it can match a VQC, but only with a large stored reference set;
- its advantage on this dataset came partly from testbed features.

**For your mixture-of-experts goal:**
- **The model matters less than the features.** Every result moved when testbed features were removed, while RF on behavioural features stayed strong.
- **The next study should therefore test generalisation:** small experts per attack family, built on **security-informed, behaviour-based features** (defined by the attack mechanism, e.g. MITRE ATT&CK; scale-free; no TTL, IPs, absolute timing or window-size artefacts), and evaluated **leave-one-dataset-out**.
  - **Recon:** UNSW-NB15, BoT-IoT, ToN-IoT, e.g. via their NetFlow v3 versions with identical features, then CIC-IoT-2023 and CIC IoT-DIAD 2024.
  - **Brute force:** CSE-CIC-IDS2018, ToN-IoT, CIC-IoT-2023, IoT-DIAD 2024.
- **Quantum experts become one model choice among several,** compared on identical inputs with classical ones.
- **Design hint from this study:** behaviour features often need *threshold-like* decisions (RF ≫ LogReg on Spoofing). Smooth quantum kernels struggle with those, so features may need binarising or ranking before encoding.

---

## 13. How to reproduce each step

```bash
# run everything from inside study1_cic_iot_2023/ (data now lives in ../data/)
cd study1_cic_iot_2023

# preprocessing (stages 1-4)
python preprocessing/prepare_cic_iot_2023.py inventory --data ../data/CIC-IOT-2023
python preprocessing/prepare_cic_iot_2023.py dedup     --data ../data/CIC-IOT-2023
python preprocessing/prepare_cic_iot_2023.py write     --data ../data/CIC-IOT-2023
python preprocessing/prepare_cic_iot_2023.py task --attack Spoofing --k 8
python preprocessing/prepare_cic_iot_2023.py task --attack Recon --k 8

# Exp 3: confirmation with [E] (single configuration)
python experiments/run_qmel_task.py --task prepared/tasks/Spoofing_vs_Benign --features mrmr --k 4 --n-train 200 --seeds 5 6 7 8 9 10 11 12 13 14

# Exp 4 + 5: learning curves and qubit sweep
python experiments/sweep_qmel.py --families Spoofing Recon --features mrmr --k 2 4 6 8 --n-train 10 25 50 100 200 400 800 --seeds 0 1 2 3 4 5 6 7 8 9 --jobs 9 --out results/sweep

# Exp 6: cost comparison + [D]
python experiments/sweep_qmel.py --families Spoofing --features mrmr --costs hs normalized --k 6 8 --n-train 25 100 400 --seeds 0 1 2 3 4 5 6 7 8 9 --jobs 9 --out results/focus
python experiments/sweep_qmel.py --families Recon --features mrmr --costs hs normalized --k 8 --n-train 25 100 400 --seeds 0 1 2 3 4 5 6 7 8 9 --jobs 9 --out results/focus

# Exp 7 robustness: A fresh seeds, B without testbed features, C fewer stored states
python experiments/sweep_qmel.py --families Spoofing --features mrmr --costs normalized --k 6 8 --n-train 25 100 400 --seeds 10 11 12 13 14 15 16 17 18 19 --jobs 9 --out results/confirm
python preprocessing/prepare_cic_iot_2023.py task --attack Spoofing --k 8 --exclude Time_To_Live HTTPS   # then move the output to prepared/tasks_noTB/
python experiments/sweep_qmel.py --task-dir prepared/tasks_noTB --families Spoofing --features mrmr --costs normalized --k 6 8 --n-train 100 400 --seeds 0 1 2 3 4 5 6 7 8 9 --jobs 9 --out results/noTB
python experiments/sweep_qmel.py --families Spoofing --features mrmr --costs normalized --k 8 --n-train 100 400 --seeds 10 11 12 13 14 15 16 17 18 19 --n-ref 10 --jobs 9 --out results/nref10
```

Experiments 1–2 were run with earlier versions of `run_qmel_task.py` (without input scaling, and without [E]/[D]). The current version reproduces them with `--no-input-scaling` and with the arms ignored.

**Result folders:**
- `results/sweep`: Exp 4–5
- `results/focus`: Exp 6–7
- `results/confirm`, `results/noTB`, `results/nref10`: robustness tests A, B, C

Each folder holds `rows.csv` (every arm, seed and metric), `qmel.csv` (QMeL diagnostics) and the analysis tables.
