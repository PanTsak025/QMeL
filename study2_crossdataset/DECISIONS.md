# Study 2: decision log

Every methodological decision of Study 2 is recorded here **before** it is applied. Each entry records:
- the **decision**;
- the **alternatives** considered;
- the **reasoning**;
- the **evidence** from our own outputs (script, section, numbers);
- the **reference** (paper or established practice).

Status: `PENDING` (proposed, evidence still needed) → `ACCEPTED` / `REJECTED` (with the evidence that decided it).
References marked † still need their full bibliographic details checked before publication.

Scope so far: attack family **Recon**; datasets **NF-UNSW-NB15-v3** (2,365,424 flows), **NF-BoT-IoT-v3** (16,933,808 flows), **NF-ToN-IoT-v3** (27,520,260 flows); all three have the same 55 columns.

---

## D1. IPs, ports and timestamps are never model inputs — `ACCEPTED`
- **Decision:** `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_SRC_PORT`, `L4_DST_PORT`, `FLOW_START_MILLISECONDS` and `FLOW_END_MILLISECONDS` are used **only** to group flows (windows) and to split data. They are never features.
- **Alternatives:** use them as features (common in published NIDS work).
- **Reasoning:** they identify *who* and *when* in one testbed, not *how* an attack behaves. They cannot transfer to another network.
- **Evidence:** Step 1 §6. All 17,074 Recon flows come from 4 source IPs in 175.45.176.0/24; benign traffic comes from 36 other IPs. The source IP alone would separate the classes.
- **References:**
  - Arp et al., *Dos and Don'ts of Machine Learning in Computer Security*, USENIX Security 2022 (spurious correlations) †
  - Sommer & Paxson, *Outside the Closed World*, IEEE S&P 2010 †

## D2. Flow-level data: drop exact duplicates and multi-label vectors — `PENDING`
- **Decision:** for **flow-level** models, keep each exact duplicate once (on behaviour columns) and remove feature vectors that carry more than one label.
- **Alternatives:** keep duplicates; keep one label per conflicting vector by majority vote.
- **Reasoning:**
  - duplicates on both sides of a split leak (memorisation is rewarded);
  - conflicting vectors cannot be learned.
  - This is the protocol of Study 1 and of our earlier paper.
- **Evidence:** Step 1 §5.
  - 47.9% of rows are exact duplicates (Recon 30.2%, benign 49.4%);
  - 1,270 feature vectors carry more than one label (0.85% of rows), some of them Recon together with Exploits/Fuzzers.
- **References:**
  - Engelen et al., *Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study*, 2021 †
  - our CIC-IoT-2023 audit paper
- **Open:** whether duplicates are defined on all behaviour columns or after the feature-exclusion decisions (D8).

## D3. Behaviour windows are built from the non-deduplicated flow stream — `PENDING`
- **Decision:** window features are computed from **all** flows of a source in a window, before any deduplication.
- **Alternatives:** build windows after deduplication.
- **Reasoning:** window features count repetition and fan-out. Removing identical probes would destroy exactly the behaviour being measured. Leakage at the window level is handled by the split (D4), not by deduplication.
- **References:**
  - time-based traffic features: Lee & Stolfo, *A framework for constructing features and models for intrusion detection systems*, ACM TISSEC 2000 †
  - UNSW-NB15's own connection-count features (`ct_*`): Moustafa & Slay, MilCIS 2015 †

## D4. Split by capture session / time, not at random — `PENDING`
- **Decision:** train and test on different capture sessions or time blocks.
- **Alternatives:** random split; hash split (Study 1).
- **Reasoning:** flows and windows from the same scan campaign are strongly correlated. Random splits leak, and inflate scores ("temporal snooping").
- **Evidence (Step 2 §C):** two capture sessions, 624 h apart:
  - session 0: 22 Jan 2015, about 12.6 h — benign 1,117,890 · Recon **2,155** · other attacks 15,307;
  - session 1: 18 Feb 2015, about 12 h — benign 1,119,841 · Recon **14,919** · other attacks 95,312.
- **Status:** feasible (both sessions contain Recon). **Open before accepting:** is Recon the same *kind* of behaviour in both sessions (ports and services)? Otherwise the split also measures a change of attack mix. Both directions (train 0 → test 1, and 1 → 0) to be reported.
- **References:**
  - Arp et al. 2022 †
  - Pendlebury et al., *TESSERACT: Eliminating Experimental Bias in Malware Classification across Space and Time*, USENIX Security 2019 †

## D5. Missing bytes-per-second values — `ACCEPTED: drop the two columns`
- **Observation:** `SRC_TO_DST_SECOND_BYTES` and `DST_TO_SRC_SECOND_BYTES` are missing in 122,493 rows (Step 1 §2).
- **Evidence:** Step 2 §A. 100% of the missing rows have `FLOW_DURATION_MILLISECONDS == 0`. Zero-duration flows are 5.2% of all rows (≈ 123k), so missing = zero duration. Class mix of missing rows: benign 70.8%, other attacks 24.5%, Recon 4.7%.
- **Decision:** don't use these two columns.
- **Reasoning:** bytes per second is *undefined* (division by zero), not lost. The column is a function of bytes and duration, which stay available. Dropping the columns needs no imputation rule and keeps every flow.
- **Alternatives rejected:**
  - impute a value (arbitrary, and it would invent information);
  - drop the 5.2% of rows (removes real flows, unevenly across classes).

## D6. Recon threat model and behaviour features — `PENDING`
- **Decision (to be made):** define Recon features from the **mechanism of scanning** *and* from what the Recon class actually contains here.
- **Reasoning:** failed-connection ratios per source are the basis of established scan detection.
- **Evidence so far:** Step 1 §7 contradicts the naive "1-packet probe" picture. Median Recon flow: 10 packets in, 6 out, about 0.5 s, `TCP_FLAGS = 19` (FIN+SYN+ACK, no PSH). That suggests completed connections without data, e.g. service probing.
- **Evidence (Step 2 §D, NF-UNSW-NB15-v3):**
  - Recon here is mostly **service-specific probing**, not port sweeping: destination port 111 (RPC portmapper) 51.3%, 80 15.6%, 179 9.2%, 860 4.6%, 520 3.9%, 21 2.1%; only 10 target hosts.
  - Classic scan signals don't hold:
    - **port fan-out is higher for benign** sources (median 53 distinct ports per minute);
    - **RST never appears in any class** (0.0%), so failed-connection detectors (TRW) can't be applied here.
  - Strong signals are **not Recon-specific**: no reply (Recon 35.6% vs benign 1.3%, but other attacks 27.8%); handshake without data (Recon 87.4%, benign 0.0%, other attacks 58.4%); median duration 521 ms vs benign 28 ms.
- **Consequence:**
  - the threat model must cover **service discovery** (ATT&CK T1046), not only port sweeps;
  - features may only use signals present **in all datasets** (to be checked on BoT-IoT and ToN-IoT before any feature is defined).
- **References:**
  - Jung, Paxson, Berger & Balakrishnan, *Fast Portscan Detection Using Sequential Hypothesis Testing*, IEEE S&P 2004 (TRW) †
  - MITRE ATT&CK T1046 (Network Service Discovery) and T1595 (Active Scanning)

## D7. Window labelling rule and window sizes — `PENDING`
- **Options:** a window is "Recon" if (a) every flow is Recon, (b) most flows are Recon, (c) at least one flow is Recon.
- **Reasoning needed:** depends on how mixed attacker windows are, since attacker IPs probably also send other attack families. It also depends on how many flows a window needs for stable ratios.
- **Evidence (Step 2 §B, §E, grouping by source IP):**
  - the 4 attacker IPs send **all** attack families, interleaved (≈ 10–11k Exploits, 8–9k Fuzzers, 3.8–4.6k Recon each);
  - Recon-containing windows also contain other attacks in **90.7% (10 s), 99.9% (60 s), 100% (300 s)** of cases; pure Recon windows are 9.3%, 0.1%, 0%.
- **Consequence:** in this dataset a per-source window describes "an attacker host", not "Recon". Filtering a window's flows by label would be leakage (labels aren't available at detection time), so it's excluded.
- **Open:** do windows per (source, destination host) or (source, destination port) give purity **with** more than one flow per window? Check purity *and* flows per window together. If not, Recon in this dataset is modelled per flow.

## D8. TTL and TCP-window columns — `PENDING`
- **Candidates:** `MIN_TTL`, `MAX_TTL`, `TCP_WIN_MAX_IN`, `TCP_WIN_MAX_OUT`.
- **Reasoning:** these reflect the operating system and the network topology (fingerprints), not attack behaviour. In Study 1, removing `Time_To_Live` erased an apparent quantum advantage.
- **Plan:** don't exclude them by assumption. Run a single-feature shortcut audit in-dataset and a cross-dataset stability check (Step 4), then decide.

## D9. Candidate generator artefacts (shortcut suspects) — `PENDING`
- **Observations (Step 2 §D, NF-UNSW-NB15-v3):**
  - "handshake without data" (SYN+ACK, no PSH) is **exactly 0.0%** in 2,237,731 benign flows. Real benign traffic normally contains aborted or empty connections, so this suggests the benign traffic generator always sends data;
  - **no flow of any class contains RST**.
- **Plan:** treat both as shortcut suspects. Compare their distributions in BoT-IoT and ToN-IoT, and include them in the single-feature audit (Step 4). Use a signal only if it behaves consistently across datasets.

## D10. A family expert is also evaluated for specificity — `PENDING`
- **Decision:** evaluate a Recon expert on **Recon vs benign** *and* on **Recon vs other attacks**.
- **Reasoning:** in NF-UNSW-NB15-v3 the strongest Recon-vs-benign signals are shared by all generated attacks (D6). Without the specificity test, a "Recon expert" may only learn "attack generated by this testbed", which defeats per-family experts.

## D11. Define the family by behaviour, not by label name — `ACCEPTED (2026-12-08)`
- **Evidence (Step 2 §D, all three datasets):**

  | Recon per flow | UNSW-NB15 | BoT-IoT | ToN-IoT (`scanning`) |
  |---|---|---|---|
  | median packets in / out | 10 / 6 | 1 / 1 | 1 / 0 |
  | half-open | 4.8% | 92.0% | 79.2% |
  | server RST | 0.0% | 93.3% | 15.1% |
  | distinct destination ports | 707 (51% port 111) | 65,536 | 65,535 |

  BoT-IoT and ToN-IoT contain classic TCP port scanning. UNSW-NB15 "Reconnaissance" is mostly service probing.
- **Proposal:**
  - first expert = **TCP port scanning** (ATT&CK T1046), trained and tested on BoT-IoT and ToN-IoT, later CIC-IoT-2023 PortScan/OSScan;
  - transfer to UNSW-NB15 Recon is reported explicitly as transfer to a different sub-behaviour (service discovery).
- **Reasoning:** a cross-dataset test is only meaningful if the "same family" means the same behaviour in every dataset.
- **Refinement (accepted):** the **family is Reconnaissance** (tactic), not "TCP port scanning" (one variant).
  - The training data is dominated by one variant: BoT-IoT Recon 97.3% TCP, ToN-IoT 99.8% TCP.
  - So candidate features are split into **protocol-independent core** features and **TCP-only auxiliary** features.
  - Generalisation is tested explicitly to variants not seen in training: UDP scans (UDP-dominated scan windows; ICMP "unreachable" replies), and UNSW-NB15 service probing (flow level).
- **UNSW-NB15 (Step 2 rerun, §E):** no grouping gives windows that are both pure and multi-flow.
  - (source, destination host): pure 77.2% at 10 s, but median 1 flow and 89.8% of windows < 5 flows; at 60 s pure 32.5%.
  - (source, destination port): median 1 flow at 10 s.
  - So UNSW-NB15 Recon is studied **per flow only**.

## Cross-dataset evidence (Step 1 + 2, all three datasets)
- **Benign looks like scanning per flow in BoT-IoT and ToN-IoT:**
  - ≤ 2 packets in: 74.0% / 94.6% (UNSW-NB15: 18.4%);
  - half-open: 64.0% / 55.2% (UNSW-NB15: 0.0%).

  Scanning is only distinguishable as a multi-flow pattern, which is the argument for windows.
- **D9 evidence:**
  - "handshake without data" in benign traffic: UNSW-NB15 0.0%, BoT-IoT 64.0%, ToN-IoT 22.2%;
  - server RST in benign traffic: 0.0%, 78.8%, 14.9%.

  Both behave inconsistently across datasets, so they are not used as invariant signals.
- **Attackers also send traffic labelled benign:**
  - BoT-IoT: 93% of benign flows (48,453 / 51,989) come from the 8 scanning IPs;
  - ToN-IoT: the 3 IPs that send 96% of the scans also send millions of benign flows (e.g. 192.168.1.32: 3.6M benign, 690k scanning, 1.0M password, 314k XSS).

  This is either real background traffic or attack traffic labelled benign; possible label noise.
- **Window purity at 10 s:**
  - per source: Recon windows also contain other attacks in UNSW-NB15 90.7%, BoT-IoT 0%, ToN-IoT 0%; also benign in 0%, 9.6%, 98%; median Recon share 33%, 100%, 2.3%;
  - per (source, destination host), mostly Recon: BoT-IoT 99.4%, ToN-IoT 59.2%, UNSW-NB15 pending rerun;
  - per (source, destination port): median 1 flow per window in every dataset checked, so that key is rejected (it's per-flow again).
- **Sessions:**
  - BoT-IoT: Recon in 3 sessions (15, 21, 22 May 2018), separate from its DoS/DDoS session (4 June 2018);
  - ToN-IoT: all scanning in 1 session (23–24 April 2019), so in-dataset splits there use time blocks within the session.
- **Duplicates:** BoT-IoT 96.0%, ToN-IoT 78.4%, UNSW-NB15 47.9%. Conflicting vectors: 722 / 69,089 / 1,270.
- **D5 holds:** BoT-IoT 1,052,105 missing values, all on zero-duration flows. ToN-IoT none.
- **BoT-IoT benign is tiny:** 51,989 flows (0.3%), mostly from attacker machines.

## D7 update — `ACCEPTED (2026-12-08)`
- Window per source (also tested per source + destination host).
- **Label = "at least k scan flows in the window"** (k = 5; sensitivity 3 / 5 / 10). No majority rule: in ToN-IoT scan traffic is about 2% of its source's window, yet the source *is* scanning.
- **Reference:** TRW (Jung et al. 2004) reports detection after about 4–5 connection attempts. † (check the exact figure)
- **Main setting fixed in advance:** w = 10 s, k = 5. Sensitivity: w ∈ {10, 60} s, k ∈ {3, 5, 10}.
- **Other window labels:**
  - BENIGN = no attack flow of any family from that source in the window;
  - windows with 1..k−1 scan flows, or with other attacks but no scanning = AMBIGUOUS (counted, not used).

## D6 update — `ACCEPTED (2026-12-08)`
- Candidate features: counts and ratios computed **among the source's short or half-open flows** in the window (distinct ports and hosts probed, share half-open, share with no reply), so that benign traffic in the same window does not hide the scan.
- **Next check (Step 2b):** for each candidate, the direction and size of the scanning-vs-benign difference **in every dataset**. Keep only features that are consistent across all of them.

## D12. Which benign windows are trusted — `ACCEPTED (2026-12-08)`
- **Main:** benign windows = no attack flow at all (realistic: real hosts also generate background traffic).
- **Sensitivity:** benign windows only from hosts that never send an attack flow (removes possible label noise, e.g. ToN-IoT attacker IPs sending millions of "benign" flows).
- **Reasoning:** Step 2 §B showed that attacker machines also send traffic labelled benign: BoT-IoT 93% of benign; ToN-IoT millions of flows. Whether this is background traffic or mislabelled attack traffic can't be told from the data.

## D13. Datasets for the Recon expert: phases — `ACCEPTED (2026-12-08)`
- **Phase A (now):** BoT-IoT ↔ ToN-IoT, train on one and test on the other, both directions.
- **Phase B (planned):** add a third scanning dataset by converting raw captures (e.g. CIC-IoT-2023 PortScan/OSScan/HostDiscovery/PingSweep) to the same NetFlow features. The conversion must be validated against NF-v3 feature definitions.
- **Reasoning:** two datasets are enough to build and debug the pipeline, but thin for a generalisation claim.

## Pre-registered rule for Step 2b (fixed before any result)
A candidate feature is **invariant** if, in the main setting (w = 10 s, k = 5), its single-feature ROC-AUC (SCAN vs BENIGN windows) lies on the same side of 0.5 in every dataset **and** |AUC − 0.5| ≥ 0.10 in each. Protocol-mix features (TCP / UDP share) are reported as context only, never as candidates.

## Step 2b results (first run, main setting w = 10 s, k = 5)
- **Window counts:**
  - BoT-IoT: SCAN 17,185 (3,348 UDP-dominated) · BENIGN 10,001 (1,635 from never-attacking hosts) · AMBIGUOUS 5,195;
  - ToN-IoT: SCAN 2,911 (15 UDP-dominated) · BENIGN 191,981 (52,720 clean) · AMBIGUOUS 52,048.
- **Passed the pre-registered rule** (AUC BoT-IoT / ToN-IoT):
  - core: log_flows ≡ flows_per_s 0.876/0.972 (the same information); short_distinct_dports 0.825/0.962; distinct_dports 0.824/0.959; short_distinct_dsts 0.734/0.962; bytes_per_pkt 0.159/0.303 (lower in scans);
  - TCP-only: halfopen_share 0.773/0.697; halfopen_distinct_dports 0.729/0.850.
- **Failed, and why:**
  - distinct_dsts 0.462/0.948: scan style differs (BoT-IoT vertical, 1 host per window; ToN-IoT about 9 hosts);
  - noreply_share 0.371/0.591: target behaviour differs (RST vs silence);
  - short_share 0.764/0.592 (too weak in ToN-IoT);
  - dport_diversity 0.426/0.304;
  - log_icmp_unreach_rcvd 0.508/0.584 (ICMP replies rare or not captured).
- **UDP generalisation (BoT-IoT UDP-dominated scan windows):** core features still separate (distinct_dports 0.902, short_distinct_dports 0.903, log_flows 0.966, bytes_per_pkt 0.021). The TCP-only halfopen_distinct_dports fails (0.400), as expected. This supports the core + TCP-only design (D11).
- **Clean benign (D12):** BoT-IoT AUCs rise strongly with benign from never-attacking hosts only (log_flows 1.000, bytes_per_pkt 0.010). The "benign" traffic from attacker machines is more scan-like, consistent with possible label noise.

## D14. Post-hoc robustness checks added after the first Step 2b run — `ACCEPTED (2026-12-08), declared post hoc`
- **Volume confound:** SCAN requires ≥ k scan flows, while BENIGN windows may have 1 flow (BoT-IoT median benign window = 1 flow). Count features are therefore partly high **by construction**.
  - Check: AUC_volume_matched compares SCAN windows only with BENIGN windows that also have ≥ k flows, and the invariance rule is repeated on it.
  - Features that pass only without volume matching are treated as **intensity** features (evadable by slow scans).
- **Redundancy:** Spearman correlation between the features that pass. log_flows and flows_per_s are identical by definition; one is dropped.
- **Status:** declared as post hoc. The pre-registered verdict is reported unchanged next to it.

## Step 2b v2 results (post-hoc checks, main setting w = 10 s, k = 5)
- **Volume-matched AUC** (SCAN vs benign windows with ≥ 5 flows; BoT-IoT 2,945, ToN-IoT 86,822 such windows):
  - **ToN-IoT: features survive** (log_flows 0.939, short_distinct_dports 0.917, short_distinct_dsts 0.938, distinct_dports 0.912, halfopen_share 0.750, bytes_per_pkt 0.179);
  - **BoT-IoT: every feature collapses to ≈ 0.5** (0.47–0.58).
  - So no feature passes the invariance rule on volume-matched windows.
- **Redundancy:**
  - log_flows ≡ flows_per_s (ρ = 1.00);
  - halfopen_share ~ halfopen_distinct_dports (0.92 / 0.97);
  - distinct_dports ~ short_distinct_dports (0.96 in BoT-IoT, 0.54 in ToN-IoT).
- **Feature relationships differ across datasets** (e.g. bytes_per_pkt vs distinct_dports ρ = −0.71 BoT-IoT, 0.00 ToN-IoT). Marginal invariance does not guarantee that a multivariate model transfers; the final test must be train-on-one, test-on-the-other.

## D15. Is the BoT-IoT collapse label noise or feature insufficiency? — `ANSWERED (2026-12-08): label noise strongly supported in BoT-IoT`
- **Hypothesis 1 (label noise):** busy "benign" windows of BoT-IoT's attacking machines (93% of its benign flows come from them) are in fact scanning.
  - Prediction: SCAN vs busy benign of **never-attacking** machines separates again, while SCAN vs busy benign of **attacking** machines stays ≈ 0.5.
- **Hypothesis 2 (feature insufficiency):** busy benign traffic genuinely looks like scanning.
  - Prediction: both stay ≈ 0.5.
- **Consequence:**
  - under H1, BoT-IoT benign windows of attacking machines are excluded or reported separately (a data-quality finding);
  - under H2, the feature set must be extended (e.g. the multi-view or temporal mechanisms).
- **Status:** check designed after seeing the Step 2b v2 result, so it's declared post hoc.
- **Result (Step 2c, w = 10 s, k = 5):**
  - **BoT-IoT:**
    - 2,940 of 2,945 busy benign windows come from attacking machines (192.168.100.150: 776, .148: 771, .149: 721, .147: 528, .3: 103); only **5** come from never-attacking machines, too few for an AUC;
    - the medians of those 2,940 windows are **identical to SCAN windows on all 9 features** (log_flows 2.398, 10 ports, 1 host, 40.0 bytes/packet, no-reply 0, short share 1, half-open 1);
    - so they behave exactly like scans. H1 (label noise) is strongly supported, but not formally tested. The cause of the mislabelling is unknown and not speculated on.
  - **ToN-IoT:**
    - SCAN vs busy benign of never-attacking machines (24,084 windows): log_flows 0.979, short_distinct_dports 0.982, short_distinct_dsts 0.973, bytes_per_pkt 0.123, halfopen_share 0.866;
    - vs attacking machines' busy benign (62,738): 0.924 / 0.892 / 0.924 / 0.201 / 0.734.
    - The features capture scanning behaviour. ToN-IoT attacker-machine benign does not look scan-like (median half-open share 0).
  - **Unstable features:** short_share changes direction across benign groups in ToN-IoT (0.452 vs 0.738); noreply_share swings (0.955 vs 0.659).
- **Decision:** BoT-IoT benign windows of attacking machines are excluded as unreliable labels and reported as a data-quality finding. BoT-IoT clean benign = 1,635 windows, almost all with < 5 flows.

## D16. Feature set of the Recon expert — `PROPOSED`
| Feature | Group | Evidence |
|---|---|---|
| short_distinct_dports | core | AUC 0.825 / 0.962 (BoT-IoT / ToN-IoT); UDP scans 0.903; vs clean busy benign (ToN-IoT) 0.982 |
| short_distinct_dsts | core | 0.734 / 0.962; UDP 0.755; clean busy 0.973; ρ with short_distinct_dports 0.77 / 0.81 |
| bytes_per_pkt | core | 0.159 / 0.303 (lower in scans); UDP 0.021; clean busy 0.123 |
| log_flows | core, **intensity** | 0.876 / 0.972; UDP 0.966; clean busy 0.979; evadable by slow scans, so reported as an intensity feature |
| halfopen_share | TCP-only | 0.773 / 0.697; clean busy 0.866; 0 for UDP scans |

**Dropped:**
- flows_per_s (identical to log_flows);
- distinct_dports (ρ = 0.96 with short_distinct_dports in BoT-IoT);
- halfopen_distinct_dports (ρ ≥ 0.92 with halfopen_share);
- short_share and noreply_share (unstable direction);
- distinct_dsts, dport_diversity, log_icmp_unreach_rcvd (failed the pre-registered rule).

5 features → 5 qubits (4 core + 1 TCP-only).

## D17. Evaluation design: detection and false alarms measured separately — `PROPOSED`
- **Reason:** BoT-IoT's benign side is unreliable (D15). Detection and false alarms are therefore measured on the data where each is trustworthy.
- **Detection rate:** on each dataset's SCAN windows, with the threshold set on the **training** dataset's benign windows.
- **False-alarm rate:** on clean benign windows (never-attacking machines) of each dataset, plus **UNSW-NB15 benign hosts** as an unseen network. Its Recon can't be windowed (D7), but its benign side is large and clean (≈ 2.2M flows from never-attacking machines).
- **Main transfer:** train on ToN-IoT (reliable labels on both sides) → test detection on BoT-IoT scans, false alarms on UNSW-NB15 + BoT-IoT clean benign. The reverse direction is reported with the caveat on BoT-IoT benign labels.
- **Also reported:** in-dataset results with a time-block split (D4), detection at a fixed 1% false-alarm rate, UDP-dominated scan windows separately.

## Observations to keep in mind
- 26,820 flows labelled **benign** have an attacker IP as *destination* (Step 2 §B). These are connections opened by victims towards the attackers, a possible labelling inconsistency. To be checked when building windows.

---

## Reproducibility record
| Step | Script | Command (run from `study2_crossdataset/`) | Output |
|---|---|---|---|
| 1 | `step1_inventory.py` | `python step1_inventory.py --csv ../data/NetFlow-v3/NF-UNSW-NB15-v3.csv --family "recon\|scan"` | `results/NF-UNSW-NB15-v3_inventory.json` |
| 2 | `step2_diagnostics.py` | `python step2_diagnostics.py --csv ../data/NetFlow-v3/<dataset>.csv --family "recon\|scan"` (all three datasets) | `results/<dataset>_step2_diagnostics.json` |
| 2c | `step2c_label_check.py` | `python step2c_label_check.py --names BoT-IoT ToN-IoT` | `results/step2c_label_check_*.csv` |
| 2b | `step2b_window_features.py` (v2: + volume-matched AUC, redundancy table) | `python step2b_window_features.py --csv ../data/NetFlow-v3/NF-BoT-IoT-v3.csv ../data/NetFlow-v3/NF-ToN-IoT-v3.csv --names BoT-IoT ToN-IoT --family "recon\|scan"` | `results/step2b_*.csv`, `prepared/windows_*.parquet` |

Software used so far: Python 3.14.10, numpy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1, PennyLane 0.45.1 (recorded 2026-12-08).

Also record the software versions with every run:
```bash
python -c "import sys, numpy, pandas, sklearn, pennylane; print(sys.version); print('numpy', numpy.__version__, '| pandas', pandas.__version__, '| sklearn', sklearn.__version__, '| pennylane', pennylane.__version__)"
```