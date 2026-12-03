# Quantum Metric Learning (QMeL) for Network Intrusion Detection: a beginner's guide

This guide builds the ideas step by step. It draws on four papers: Lloyd et al. 2020, Kim & Bekiranov 2022, Parzygnat et al. 2024, and Jäger et al. 2025/26 (Q-FLAIR). It ends with what the field currently says, an honest assessment of your Mirai / CIC-IoT-2023 idea, and the steps to run it with the code in this repo.

---

## 0. The 30-second version

A quantum classifier has two parts:

```
classical x ──► [ feature map Φ(x) ] ──► |x⟩ (a quantum state) ──► [ measurement M ] ──► f(x) = ⟨x|M|x⟩
```

* **Usual VQC:** fix Φ (for example angle or ZZ encoding), then put a trainable circuit U(w) before the measurement and train w.
* **QMeL (Lloyd et al. 2020):** train Φ itself so that the two classes end up **far apart** in Hilbert space. Once they are, the best measurement is *known analytically*, so you don't need to train one:
  * classes separated in trace (ℓ1) distance → **Helstrøm measurement**
  * classes separated in Hilbert–Schmidt (ℓ2) distance → a simple **overlap / fidelity measurement** (SWAP test)

This is the quantum version of classical *metric learning* (siamese and contrastive networks). Train the representation so that similar items sit close and dissimilar items sit far apart. Then the classifier becomes almost trivial.

---

## 1. Foundations you need first

### 1.1 Quantum state = vector, overlap = similarity
* n qubits → a unit vector |ψ⟩ in ℂ^(2ⁿ). For 4 qubits that is a 16-dimensional complex vector.
* Similarity of two states: the **fidelity** |⟨ψ|φ⟩|² ∈ [0,1]. It is 1 for identical states and 0 for orthogonal ones.
* A *set* of states (a class) is described by a **density matrix**: ρ = (1/M) Σᵢ |ψᵢ⟩⟨ψᵢ|.
  * tr(ρ²), the **purity**, equals the average pairwise fidelity *inside* the class. It is 1 if all members map to the same state (a tight cluster) and 1/2ⁿ if they are spread out completely.
  * tr(ρσ) equals the average fidelity *between* classes. It is 0 if the two classes are orthogonal.

### 1.2 Feature map / encoding / embedding (three names for one thing)
A **feature map** is a circuit Φ(x) whose gate angles depend on x: |x⟩ = Φ(x)|0…0⟩. Common choices:

| Encoding | How | Qubits for d features | Notes |
|---|---|---|---|
| Basis | bits of x → \|0⟩/\|1⟩ | d·(bits) | discrete data only |
| **Angle** | RX(xᵢ) or RY(xᵢ) on qubit i | d | simple, product state, classically easy |
| Amplitude | x/‖x‖ as the amplitudes | log₂ d | deep state-preparation circuits |
| **IQP / ZZ feature map** (Havlíček 2019) | H, RZ(xᵢ), ZZ(xᵢxⱼ) layers | d | believed hard to simulate classically |
| **Data re-uploading** (Pérez-Salinas 2020) | repeat [encode x → trainable layer] L times | any | more layers → more Fourier frequencies |

Key fact (Schuld, Sweke & Meyer 2021): a circuit with angle encoding computes a **Fourier series in x**. The encoding gates set *which frequencies* are available. The trainable gates set the *coefficients*. Re-uploading x L times gives frequencies up to L. That is why the QMeL circuit repeats RX(x) in every layer.

### 1.3 Every quantum classifier is a kernel method
Schuld & Killoran 2019 and Schuld 2021 show that a quantum model f(x) = ⟨x|M|x⟩ is a linear model in the space of density matrices. The kernel it implicitly uses is the **fidelity kernel**:

  κ(x, x') = |⟨x|x'⟩|² = |⟨0|Φ(x')† Φ(x)|0⟩|²

So *the feature map defines the kernel, and the kernel defines what the model can learn*. A bad feature map can't be rescued by a clever measurement. That observation is the motivation for training the map, which is QMeL.

---

## 2. QMeL step by step (Lloyd, Schuld, Ijaz, Izaac, Killoran, arXiv:2001.03622)

### 2.1 Setup
* Class A (attack, y=+1) gives the ensemble ρ = (1/M_a) Σ_a |a⟩⟨a|.
* Class B (benign, y=−1) gives the ensemble σ = (1/M_b) Σ_b |b⟩⟨b|.
* The feature map Φ(x, θ) has trainable θ.

### 2.2 The cost
The Hilbert–Schmidt distance is

  D_hs(ρ,σ) = tr[(ρ−σ)²] = tr(ρ²) + tr(σ²) − 2·tr(ρσ)

and the training cost is

  **C = 1 − ½·D_hs**, with values in [0,1].

Read it term by term:
| Term | Meaning | Training wants |
|---|---|---|
| tr(ρ²) | attacks cluster tightly | ↑ |
| tr(σ²) | benign traffic clusters tightly | ↑ |
| tr(ρσ) | attacks overlap with benign | ↓ (toward 0, orthogonal) |

Every term is an *average of pairwise fidelities*. On hardware you estimate each one with SWAP tests (2n+1 qubits) or the inversion test Φ(x')†Φ(x)|0⟩ (n qubits). In simulation (our code) you just take inner products of statevectors.

> **Classical analogue.** D_hs equals the squared **Maximum Mean Discrepancy (MMD)** between the two class distributions under the fidelity kernel. So QMeL is "learn a kernel that maximises the MMD between attack and benign traffic". It is a close cousin of *kernel-target alignment* (Hubregtsen et al. 2022).

### 2.3 Why the measurement comes for free
With linear loss L = −f(x)·y, the empirical risk of a measurement M is −tr((ρ−σ)M). Two cases follow:
* With **M = ρ − σ** (the fidelity classifier), the risk equals −D_hs. Maximising D_hs therefore minimises the risk.
  f(x) = ⟨x|ρ−σ|x⟩ = mean_a |⟨a|x⟩|² − mean_b |⟨b|x⟩|², and you predict sign(f).
  In plain words, the classifier asks: is x more similar to the attacks or to the benign traffic?
* With **M = Π₊ − Π₋** (the Helstrøm measurement, which projects onto the positive and negative parts of ρ−σ), the risk equals −2·D_tr. This needs the trace distance, which is harder to estimate. That is why Lloyd et al. train with D_hs.

### 2.4 The circuit they used (`qmel/embedding.py`)
```
x (d features) ──► W (2×d or n×d trainable linear layer) ──► x_q
repeat L times:   RX(x_q,i) on each qubit → ZZ(θ) chain → RY(θ) on each qubit
final:            RX(x_q,i)
```
The classical W makes it **hybrid**: high-dimensional data gets compressed into n angles, and W is trained *together* with θ by the same quantum cost. In their ants/bees demo, a frozen ResNet-18 produced 512 features, W was 2×512, the circuit had 2 qubits, and the training set was separated perfectly.

### 2.5 See it yourself
```bash
python tutorials/01_qmel_toy_1qubit.py
```
This reproduces their Fig. 4 on one qubit. The 1-D data is not linearly separable. Training pushes tr(ρσ) from 0.77 down to 0.20, the classes move to different regions of the Bloch sphere, and the fidelity classifier ends up with **two boundaries at x ≈ ±0.46**. *One plane in Hilbert space becomes a non-linear boundary in data space.* The script writes the plot to `tutorials/toy_bloch.png`.

---

## 3. Does it generalise? (Kim & Bekiranov 2022, *Biomolecules* 12, 1576)

Lloyd et al. only showed *training* separation. Kim & Bekiranov tested it on held-out data:

| Setting | # params | # train | Train cost | Test cost | Test F1 |
|---|---|---|---|---|---|
| Ants/bees, ResNet 512 feats | 1024 + 12 | ~245 | **0.014** | 0.993 | **0.59** ← severe overfit |
| Ants/bees + PCA (256…2) | ≤ 512 + 12 | ~245 | ≥ 0.97 | ~0.99 | ≤ 0.56 (underfit) |
| Breast cancer, 30 feats | 60 + 12 | ~340 | 0.17–0.20 | 0.28–0.36 | 0.94–0.95 |
| **Breast cancer, PCA → 8** | **16 + 12** | ~340 | 0.25 | **0.26** | **0.97** |

Lessons, all of which apply to you:
1. **Perfect training separation means nothing on its own.** Always track the HS cost on *validation/test* data. The runner prints `train_cost` and `val_cost`.
2. **QMeL obeys ordinary bias–variance rules.** Keep (#trainable params) ≪ (#training samples). The linear layer W is where the parameters blow up (n_qubits × d).
3. There is a sweet spot in input dimension. Too many features overfit, and too few (PCA to 2 or 4) lose expressivity.
4. The fidelity (kNN-like) classifier is a **kernel classifier** with uniform weights α = 1/M. It is simple and fast, but an SVM on the same learned kernel is often better.
5. **Gram matrices** |⟨x|x'⟩|² are the best diagnostic. They should look block-diagonal on *test* data. The runner saves `gram_test_before.png` and `gram_test_after.png`.

---

## 4. The structural view (Parzygnat, Bradley, Vlasic, Pham 2024, arXiv:2412.17772)

This paper is mathematical (category theory), but the message is practical:

* An encoding ρ: X → S(H) **induces a metric on your data**: d_X(x₁,x₂) := d_quantum(ρ(x₁), ρ(x₂)). This is the *pull-back metric* (their Lemma 36). It is a genuine metric only if the encoding is **injective**. If two different flows map to the same state, the model *cannot* tell them apart, however you train the measurement. That is a concrete risk when you compress 46 features into 4 angles.
* **QMeL = learning which pull-back metric to use.** You fix the quantum metric (trace, Hilbert–Schmidt or Bures/fidelity) and learn the map. The choice of quantum metric is itself a modelling decision.
* Restricting yourself to encodings that **preserve known structure** shrinks the search space and adds inductive bias. Their examples are symmetry (equivariant / geometric QML), distances (metric learning) and topology (TDA). Larocca et al. and Thanasilp et al. argue that models without inductive bias suffer from trainability problems (barren plateaus) and kernel concentration.
* **For a security-informed design** the question becomes: *which structure of network traffic should the embedding respect?* Some candidates:
  * invariance to flow-direction or port permutations (symmetry)
  * monotonicity in rate and volume
  * protocol grouping (TCP / UDP / GRE)
  * keeping variants of one attack family close and different families far apart (metric)

  This is the principled place to put "security knowledge" into the feature map.

---

## 5. State of the art: feature-map learning today (Q-FLAIR, Jäger, Elsässer, Torabian, arXiv:2510.03389)

* **Problem:** there is no principled way to design feature maps. Fixed generic ansätze train poorly. Adaptive architecture search scales badly with feature dimension d: each probe costs O(M·d·T) circuit runs.
* **Idea:** grow the feature-map circuit **gate by gate**. A single rotation gate makes the model output a **sine curve in its angle**. So from only a few circuit evaluations you can *analytically reconstruct* how the output depends on that gate. Then you choose classically:
  1. which gate from a pool,
  2. which **feature** xₖ to feed it (this is *quantum-aware feature selection*),
  3. which weight θ to use (gate angle = θ·xₖ).

  Quantum cost per iteration drops from O(M·d·T) to O(M).
* **Results:**
  * state-of-the-art accuracy on standard QML benchmarks for both QNN (VQC) and QSVM;
  * full-resolution MNIST 3-vs-5 (784 features) trained **on IBM hardware in about 4 hours**, reaching more than 90% accuracy;
  * models **not de-quantisable** by classical Fourier surrogates (Schreiber et al. 2023), although surrogates are sometimes as accurate.
* **What it means for you:**
  * Learned feature maps beat fixed ones, which supports your premise.
  * Feature *selection* inside the quantum loop matters. That fits IDS well, where a handful of flow features carry most of the signal.
  * The SOTA objective is the downstream log-loss, not only HS distance. Q-FLAIR is a natural "stage 2" after you have QMeL working.

### Other results you must know (the sobering side)
* **Kernel concentration** (Thanasilp et al. 2022, arXiv:2208.11060): for expressive or entangling maps on many qubits, all fidelities |⟨x|x'⟩|² become exponentially close to the same value. The Gram matrix then looks flat, and both QMeL and the fidelity classifier lose signal. Keep the qubit count small, use bandwidth scaling (small W init), and watch your Gram matrices.
* **Barren plateaus** (Larocca et al. review 2024, arXiv:2405.00781): gradients vanish for deep generic circuits. QMeL's cost is a *global* fidelity-type cost, which is susceptible too.
* **Benchmarking** (Bowles, Ahmed, Schuld 2024, *"Better than classical?"*, arXiv:2403.07059): across 12 models and 6 tasks, out-of-the-box classical models usually *beat* the quantum ones, and removing entanglement often did not hurt. **Your comparisons need strong classical baselines and several seeds.**
* **De-quantisation / classical surrogates** (Schreiber et al. 2023, arXiv:2206.11740): many VQCs can be replaced by a classical Fourier model.
* **QML for intrusion detection specifically:** a 2026 audit (arXiv:2608.18155) argues that many reported "quantum advantages" in NIDS disappear under fair, noise-aware comparison. I found this in a web search and have not read it in full. It is worth reading before you write anything up.

---

## 6. Your idea: QMeL → VQC on CIC-IoT-2023 (Mirai vs benign)

### 6.1 Is the hypothesis sensible?
Yes, and it is testable. QMeL pre-training is to a VQC what contrastive pre-training is to a classical classifier. It hands the variational block a representation in which the classes are already far apart. Expected benefits:
* faster and more stable VQC training,
* better results in the **few-label** regime,
* a better kernel for the fidelity classifier or a QSVM.

I ran a smoke test on *synthetic* non-linear data (not CIC). It showed exactly the hoped-for ordering:

| arm (2 seeds, 4 qubits, 600 train) | test acc | ROC-AUC |
|---|---|---|
| A: VQC, random fixed feature map | 0.49 | 0.49 |
| B: VQC, feature map trained end-to-end | 0.70 | 0.77 |
| C: VQC on frozen **QMeL** feature map | 0.79 | 0.87 |
| D: QMeL pre-train + fine-tune | **0.83** | **0.91** |
| E: QMeL fidelity classifier (no VQC) | 0.76 | 0.89 |
| RBF-SVM / Random forest | 0.84 / 0.84 | 0.89 / 0.91 |

So QMeL clearly helps *the VQC*. It still only *matches* good classical models, which is in line with Bowles et al.

### 6.2 Pitfalls that will decide whether your result means anything
1. **Ceiling effect.** Mirai floods (GRE-ETH, GRE-IP, UDP-plain) versus benign traffic in CIC-IoT-2023 are *very* easy to separate. Protocol type alone (GRE = 47) almost gives it away, and classical models report ~99%+. If every arm scores 99.5%, you cannot see any effect of QMeL. Mitigations:
   * Use **harder negatives**, for example `--negative DDoS-UDP_Flood DoS-UDP_Flood` (Mirai-udpplain vs other UDP floods).
   * Use **few labels** (`--n-train 25…100`), where representation learning matters most.
   * Use **few features or qubits**, which forces compression.
2. **Shortcut features.** `IAT` (and possibly `Number` and `Weight`) in CIC-IoT-2023 behave like capture artefacts rather than attack behaviour. The runner drops them by default (`SUSPECT_FEATURES`). Report results with and without them.
3. **Duplicates and leakage.** Flood windows are highly repetitive. The loader removes exact duplicates *before* splitting, and fits scaler, MI selection and PCA on **train only**.
4. **Fair comparison.** QMeL arms get extra training steps (pre-training).
   * The fairest pair is **B vs D**: same total trainable parameters, different training *procedure*.
   * Also give B the same *total* optimisation budget (`--vqc-steps` = qmel + vqc steps) as a control.
   * Report trainable-parameter counts (the runner prints them).
5. **Security metrics, not just accuracy.** Report detection rate (recall), **FPR** (alarm fatigue), FNR (missed attacks), and PR-AUC. The runner reports all of them.
6. **Seeds.** Use at least 5 seeds and report mean ± std. Use a paired test (e.g. Wilcoxon) across seeds for B vs D.

### 6.3 How this feeds your security-informed adaptive Mixture-of-Experts (MoE)
QMeL gives you pieces that fit a quantum MoE naturally:
* **Experts:** one QMeL embedding per attack family (Mirai, DDoS, Recon, …) against benign traffic, each trained with its own HS cost. They are small (4 qubits) and specialised.
* **Router / gating:** the fidelity to class **prototypes**, mean_a |⟨a|x⟩|², is already a similarity score. Route x to the expert whose attack ensemble it overlaps most. This is cheap, interpretable and *adaptive*: add a new expert by adding a new ensemble.
* **Security-informed cost:** weight the terms to encode asymmetric costs, e.g. C = 1 − ½[α·tr ρ² + β·tr σ² − 2γ·tr ρσ]. Benign traffic is heterogeneous, so it may be better *not* to force σ to be tight (lower β). This is an open research question, i.e. a contribution.
* **Multi-class:** one-vs-rest HS costs, or the multi-class extension (sum of pairwise tr(ρᵢρⱼ)).

---

## 7. Steps to run it (code in this repo)

```
qmel/embedding.py       trainable feature map Φ(x,θ) (Lloyd/Kim QAOA-style + linear layer W), fidelity Gram
qmel/metric_learning.py HS cost, QMeLEmbedding.fit (RMSProp, as in the papers), FidelityClassifier
qmel/vqc.py             VQC with 4 embedding modes: random_frozen | end2end | qmel_frozen | qmel_finetune
qmel/data.py            CIC-IoT-2023 loader (Mirai vs X), dedup, train-only scaling / MI selection / PCA
qmel/metrics.py         acc, F1, detection rate, FPR, FNR, ROC-AUC, PR-AUC
experiments/run_mirai_qmel.py   arms A–F, multiple seeds, saves CSVs + Gram matrix plots
tutorials/01_qmel_toy_1qubit.py the 1-qubit toy example (start here)
```

1. **Install:** `pip install -r requirements.txt`
2. **Learn:** run `python tutorials/01_qmel_toy_1qubit.py`. Change the data and layers, and watch the three trace terms.
3. **Smoke test:** run `python experiments/run_mirai_qmel.py --synthetic --seeds 0`.
4. **Get the data.** Download the CICIoT2023 CSVs from https://www.unb.ca/cic/datasets/iotdataset-2023.html. Check that the column names match those in `qmel/data.py` (`label`, `Protocol Type`, `IAT`, …).
5. **First real run (easy task):**
   ```
   python experiments/run_mirai_qmel.py --csv-dir /path/CICIoT2023/CSV --max-files 10 --seeds 0 1 2 3 4
   ```
6. **Harder task:**
   ```
   python experiments/run_mirai_qmel.py --csv-dir ... --negative DDoS-UDP_Flood DoS-UDP_Flood --n-train 100
   ```
7. **Sweeps worth running:**
   * `--n-train` ∈ {25, 50, 100, 300}, the label-efficiency curve (the most likely place for QMeL to shine);
   * `--qubits` ∈ {2, 3, 4, 6};
   * `--emb-layers` ∈ {1, 2, 3, 4};
   * `--select-k` vs `--pca-k`;
   * `--l2` to regularise W.
8. **Read the diagnostics:**
   * `qmel_costs.csv`: is test_cost ≈ train_cost? (Kim's overfitting check.)
   * `gram_test_after.png`: block structure on *test* data?
   * the summary table: B vs D, and C vs A.
9. **Next steps:**
   * a QSVM on the learned kernel (`sklearn.svm.SVC(kernel="precomputed")` with `gram()`);
   * a shot-noise simulation (`shots=1000`);
   * Q-FLAIR-style greedy feature-map growth;
   * the MoE described in §6.3.

---

## 8. Reading and watching list

**Your four papers (read in this order)**
1. Lloyd, Schuld, Ijaz, Izaac, Killoran, *Quantum embeddings for machine learning*, arXiv:2001.03622 (2020).
2. Kim & Bekiranov, *Generalization Performance of Quantum Metric Learning Classifiers*, Biomolecules 12:1576 (2022). doi:10.3390/biom12111576
3. Parzygnat, Bradley, Vlasic, Pham, *Towards structure-preserving quantum encodings*, arXiv:2412.17772 (2024). Read §II.E on metric learning first.
4. Jäger, Elsässer, Torabian, *Quantum feature-map learning with reduced resource overhead (Q-FLAIR)*, arXiv:2510.03389.

**Foundations**
- Havlíček et al., *Supervised learning with quantum-enhanced feature spaces*, Nature 567, 209 (2019). arXiv:1804.11326
- Schuld & Killoran, *Quantum machine learning in feature Hilbert spaces*, PRL 122, 040504 (2019). arXiv:1803.07128
- Schuld, *Supervised quantum machine learning models are kernel methods* (2021). arXiv:2101.11020
- Schuld, Sweke, Meyer, *Effect of data encoding on the expressive power of variational QML models* (2021). arXiv:2008.08605
- Pérez-Salinas et al., *Data re-uploading for a universal quantum classifier*, Quantum 4, 226 (2020). arXiv:1907.02085
- Mari et al., *Transfer learning in hybrid classical-quantum neural networks* (2020). arXiv:1912.08278 (the ResNet + quantum setup QMeL re-uses)
- Book: Schuld & Petruccione, *Machine Learning with Quantum Computers*, Springer (2021).

**Closest relatives of QMeL / trainable kernels**
- Hubregtsen et al., *Training quantum embedding kernels on near-term quantum computers* (kernel-target alignment), PRA 106, 042431 (2022). arXiv:2105.02276
- Glick et al., *Covariant quantum kernels for data with group structure* (2024). arXiv:2105.03406
- *Quantum-aware classically-trained embeddings via projective metric learning (QPMeL)*, arXiv:2312.01655
- Huang et al., *Power of data in quantum machine learning*, Nat. Commun. 12, 2631 (2021). arXiv:2011.01938 (when can quantum kernels win?)

**Critical / SOTA-limits papers (read before claiming any advantage)**
- Thanasilp, Wang, Cerezo, Holmes, *Exponential concentration in quantum kernel methods*. arXiv:2208.11060
- Bowles, Ahmed, Schuld, *Better than classical? The subtle art of benchmarking QML models* (2024). arXiv:2403.07059
- Schreiber, Eisert, Meyer, *Classical surrogates for quantum learning models*, PRL (2023). arXiv:2206.11740
- Larocca et al., *A review of barren plateaus in variational quantum computing* (2024). arXiv:2405.00781

**QML for intrusion detection / IoT (from a web search; I skimmed only the titles and abstract snippets)**
- *How Quantum Is the Advantage? A Fair, Calibration- and Noise-Aware Benchmark and Attribution Audit of QML for NIDS*: https://arxiv.org/abs/2608.18155
- *Modeling Quantum Autoencoder Trainable Kernel for IoT Anomaly Detection*: https://arxiv.org/abs/2511.21932
- *Quantum Machine Learning for Cybersecurity Applications: Simulation and Hardware Validation*: https://arxiv.org/abs/2609.32911
- Hybrid quantum GNN for botnet detection on CIC-IoT-2023 (Univ. of Pisa): https://arpi.unipi.it/retrieve/fbc5602e-80e4-4b6c-be9f-5d405d79f14d/Botnet_Quantum.pdf
- Dataset: Neto et al., *CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment*, Sensors 23(13):5941 (2023). https://www.mdpi.com/1424-8220/23/13/5941

**Hands-on tutorials and courses**
- PennyLane demo *Quantum embeddings and metric learning* (the official companion to Lloyd et al.): https://pennylane.ai/qml/demos/tutorial_embeddings_metric_learning
- PennyLane demo *Training and evaluating quantum kernels* (kernel alignment): https://pennylane.ai/qml/demos/tutorial_kernels_module
- PennyLane demo *Data re-uploading classifier*: https://pennylane.ai/qml/demos/tutorial_data_reuploading_classifier
- PennyLane Codebook (interactive basics: qubits, gates, measurement): https://pennylane.ai/codebook
- Video: search YouTube for **"Qiskit Global Summer School 2021 Quantum Machine Learning"**. It is a full lecture series on kernels, feature maps, VQCs and barren plateaus, with talks by Maria Schuld, Kristan Temme and others.
