# Research: a slot-free CA1 code (2026-12-16)

Question: how can CA1 carry a fact's code without pre-assigned cell groups (slots)?
Scope: literature only. No runs, no code changes. Checks against our code are marked "code check".

## 1. Summary

1. **Safe:** turn CA1 inhibition from feedforward into fast feedback (E%-max / k-WTA, de Almeida et al. 2009). The threshold then sits relative to the most-driven cell, not to the mean drive. Our DG already gets sparse codes this way.
2. **Main:** add a direct EC → CA1 path as a teacher in wake (Hasselmo 2002; Ketz et al. 2013; Cutsuridis et al. 2010). Learn CA3 → CA1 with the covariance code that we already use for EC LII → EC LV.
3. **Unexpected:** one-shot BTSP at Schaffer synapses with a random plateau gate per fact (Bittner et al. 2017; Wu & Maass 2025). It needs no CA1 self-selection, but it is close to "slots chosen at write time".
4. Excitability allocation (Yiu 2014, Rashid 2016, Cai 2016) does not solve our problem. It links facts close in time; it does not separate them.
5. Mechanisms 2 to 4 all need mechanism 1 (a working sparse CA1) or a fixed threshold. Do mechanism 1 first.

## 2. Table

| # | mechanism | key primary sources | what it solves for us | what it needs in our code | effort | main risk |
|---|---|---|---|---|---|---|
| 1 | Feedback E%-max / k-WTA in CA1 | de Almeida, Idiart & Lisman 2009; Pouille et al. 2009; Rolotti et al. 2022 | Selects the top ~1% most-driven cells from a drive with CV 0.12; self-calibrating | Stronger, denser CA1 PYR → basket (now K 10, w 0.5); weaker CA3 → basket and tonic basket drive in wake. Opt-in flags only. No new pathway | 0.5–1 day (pilot at 1%, then 12%) | Izhikevich + CA3 population burst may give one big synchronous wave, not gamma cycles; trial noise may be larger than the cell-to-cell spread |
| 2 | EC → CA1 teacher + learned Schaffer | Hasselmo & Schnell 1994; Hasselmo, Bodelón & Wyble 2002; Ketz, Morkonda & O'Reilly 2013; Cutsuridis, Cobb & Graham 2010; Schapiro et al. 2017; Bittner et al. 2015 | The fact's scattered EC code picks its own CA1 cells; CA3 → CA1 learns to reproduce them; sleep replay then drives fact cells | New pathway EC LII → CA1 PYR (random, low K), on in wake only; covariance hook on CA3 SUP → CA1 (reuse `_cov_step`); sparse CA1 (mechanism 1) | 2–4 days | Without a sparse CA1 the teacher pattern is dense too; EC drive in sleep would confound replay readouts |
| 3 | One-shot BTSP, random plateau gate | Bittner et al. 2017; Milstein et al. 2021; Wu & Maass 2025; Grienberger & Magee 2022 | One presentation writes a sparse CA1 code; no need for CA1 to find its own winners | Python hook at the fact's wake window: draw a random gate set (~0.5–2% of CA1) per fact; raise weights from active CA3 cells to gated cells | 1–2 days | A reviewer can call the random gate "slots by another name"; capacity and overlap set by the gate fraction |
| 4 | Competitive Hebbian learning at Schaffer | Treves & Rolls 1994 (theory); Cutsuridis et al. 2010 (STDP variant) | CA1 cells self-organise into fact detectors over repeated presentations | Schaffer covariance or STDP with weight normalisation; needs mechanism 1 for the winners | 3–5 days | Same winners for all facts ("hogging"); needs normalisation; slow for one-shot facts |
| 5 | Allocation by excitability | Yiu et al. 2014; Rashid et al. 2016; Cai et al. 2016; Kastellakis et al. 2016 | Gives a rule "most excitable cells win" | Per-cell excitability offset that drifts in time; needs mechanism 1 | 1 day | Same cells win for facts close in time: links facts, lowers specificity |

## 3. Mechanisms with cited claims

### 3.1 CA1 inhibition: feedback, not feedforward, selects the most-driven cells

What the papers say:
- E%-max: a cell fires in a gamma cycle only if its excitation is within E% of the most excited cell. Feedback inhibition does the selection. E% is about the ratio of the feedback delay to the membrane time constant, estimated at 5–15% (about 10% from hippocampal data). de Almeida, Idiart & Lisman 2009, J Neurosci 29:7497, https://doi.org/10.1523/JNEUROSCI.6044-08.2009 (PMC2758634).
- Global feedforward inhibition in hippocampus and cortex staggers the recruitment of pyramidal cells over a wide input range. It normalises population output to input strength and expands dynamic range. Pouille, Marin-Burgin, Adesnik, Atallah & Scanziani 2009, Nat Neurosci 12:1577, https://doi.org/10.1038/nn.2441. So feedforward inhibition scales the output; it does not pick winners.
- Feedforward somatic inhibition in CA1 narrows the integration window to under 2 ms. Pouille & Scanziani 2001, Science 293:1159, https://doi.org/10.1126/science.1060342.
- Local feedback inhibition limits how many CA1 cells can form place fields at once. One cell forms a field reliably; large groups fail unless local inhibition is suppressed. Rolotti et al. 2022, Neuron 110:783 (PMC8897257).
- Perisomatic (PV) and dendritic (SOM) inhibition have different roles: both control in-field rate; SOM silencing raises bursts most. Royer et al. 2012, Nat Neurosci 15:769, https://doi.org/10.1038/nn.3077.
- Spatially uniform inhibition raises CA1 place-cell selectivity by suppressing out-of-field excitation. Grienberger, Milstein, Bittner, Romani & Magee 2017, Nat Neurosci 20:417, https://doi.org/10.1038/nn.4486 (code: ModelDB 225080).
- Pyramidal → interneuron connections in CA1 are local and skewed (neighbours connect more; a few hubs). English et al. 2017, Neuron 96:505, https://doi.org/10.1016/j.neuron.2017.09.033.
- Cell numbers in rat CA1: 311,500 pyramidal cells and 27,240 interneurons (about 1 per 11 pyramidal cells). Bezaire & Soltesz 2013, Hippocampus (PMID 23674373); used in Bezaire et al. 2016, eLife 5:e18566 (PMC5313080).

Code check (`replay_scaled.py`, `TARGET_INDEGREE`, lines 260–290, 1507–1518):
- Each CA1 basket cell gets 500 CA3 SUP inputs (w 0.15) and 200 CA3 DEEP inputs, plus a tonic Poisson drive (820 Hz, w 2.0, about 47 Hz alone).
- Each basket cell gets only 10 CA1 PYR inputs (w 0.5). So CA1 inhibition is almost pure feedforward plus tonic. The E%-max loop is missing.
- Each PYR gets 50 of 140 basket cells at 1% (36%): global, random. Full-scale counts are 460,000 PYR, 14,000 basket, 9,000 OLM (1 interneuron per 20 PYR; Bezaire: 1 per 11).
- §134 and §142 match the Pouille 2009 picture: more feedforward inhibition made CA1 quieter evenly and lost the fact.

Why feedback should work where §142 failed (arithmetic, Gaussian drive, not a simulation):
- A fixed threshold must sit at a precise point of a narrow distribution (CV 0.12). E%-max sets it relative to the maximum.
- With 4,600 cells, CV 0.12 and E 10%, the cells within 10% of the maximum are about 1.0% of CA1. With CV 0.55 (K 30) about 0.1–0.3%.
- §141 shows top-10% selection decodes the fact perfectly in a rate model. Whether a spiking E%-max keeps the same top set across presentations is not known.
- Our DG already uses feedback inhibition (GC → basket K 50, basket → GC K 140) and reaches sparse codes (CLAUDE.md, claim 2). This is a model-internal precedent.

What to test (sketch): opt-in flags for PYR → basket K and weight, CA3 → basket scale below 1 in wake, basket tonic drive scale. Gate = the §142 gate.

### 3.2 Direct EC → CA1 as the teacher, CA3 → CA1 learns to copy it

What the papers say:
- Acetylcholine suppresses Schaffer (s. radiatum) EPSPs much more than EC (s. lacunosum-moleculare) EPSPs: 89% vs 40% at 100 µM carbachol. Their model predicts this for encoding new associations at Schaffer synapses. Hasselmo & Schnell 1994, J Neurosci 14:3898 (PMID 8207494; PMC6576918).
- Theta has an encoding phase (strong EC input, LTP) and a retrieval phase (strong CA3 input, no LTP). Hasselmo, Bodelón & Wyble 2002, Neural Comput 14:793, https://doi.org/10.1162/089976602317318965 (author copy: people.bu.edu/hasselmo).
- In Ketz et al., EC drives CA1 in the "plus" phase (CA3 → CA1 inhibited). The difference between this target and CA3-driven recall is the error signal for CA3 → CA1. EC ↔ CA1 learns to make CA1 an invertible sparse code of EC. Error-driven learning beats Hebbian, more so for larger networks and training sets. Inhibition is k-WTA. Ketz, Morkonda & O'Reilly 2013, PLoS Comput Biol 9:e1003067, https://doi.org/10.1371/journal.pcbi.1003067 (PMC3675133).
- C-HORSE: the monosynaptic EC ↔ CA1 path learns overlapping, statistical structure; the trisynaptic path stores episodes. Schapiro, Turk-Browne, Botvinick & Norman 2017, Phil Trans R Soc B 372:20160049, https://doi.org/10.1098/rstb.2016.0049.
- Spiking CA1 microcircuit (NEURON, 100 PYR, 4 interneuron types): storage by STDP hetero-association of the EC pattern with the CA3 pattern on CA1 cells. Cutsuridis, Cobb & Graham 2010, Hippocampus 20:423, https://doi.org/10.1002/hipo.20661; code ModelDB 123815. Note: here the EC pattern itself names the active CA1 cells.
- In vivo, plateau potentials in CA1 come from properly timed EC3 plus CA3 input; they form new place fields. Bittner et al. 2015, Nat Neurosci 18:1133, https://doi.org/10.1038/nn.4062 (PMC4888374).

Fit to our model:
- We have no EC → CA1 path. `_REF_CORTEX` already calls EC LII "EC layer II/III stellate cells (direct CA1 recipient)", so the anatomy note exists.
- Contrast from a random EC → CA1 path with K 30 and 30% codes: 9 ± 2.5 active inputs, CV about 0.28 (binomial). Lower than CA3 K 30 (0.55). The §132 codes on 10% of cells would give more contrast.
- Covariance learning code exists (`_cov_step`, `run_cov_hook`, `LIILVHook`). It can be pointed at CA3 SUP → CA1 PYR with the same wake window.
- EC → CA1 must be off in sleep, or replay readouts mix the EC input with the CA3 replay. Hasselmo's ACh logic supports a wake-only switch.
- It still needs a sparse CA1. With today's dense CA1, the teacher pattern would be dense too.

### 3.3 BTSP: one-shot writing with a plateau gate

What the papers say:
- One plateau potential in one trial can create a CA1 place field. Inputs active seconds before and after the plateau are potentiated. The rule is not Hebbian in timing. Bittner, Milstein, Grienberger, Romani & Magee 2017, Science 357:1033, https://doi.org/10.1126/science.aan3846.
- BTSP is bidirectional: weak inputs potentiate, strong inputs depress (weight-dependent). Milstein et al. 2021, eLife 10:e73046, https://doi.org/10.7554/eLife.73046; code https://github.com/neurosutras/BTSP.
- Inhibiting EC3 axons blocks the learning-related reorganisation of CA1 (reward over-representation). Grienberger & Magee 2022, Nature 611:554, https://doi.org/10.1038/s41586-022-05378-6 (PMC9668747).
- BTSP-like field formation is enriched during novelty (effective learning rate up). Priestley, Bowler, Rolotti, Fusi & Losonczy 2022, Neuron 110:1978 (PMID 35447088).
- Simple BTSP model: 25,000 inputs at 0.5% active, 39,000 threshold units. For each item, each CA1 unit gets a plateau independently with p 0.005. Binary weights: an active input flips 0→1 or 1→0 with p 0.5 inside a ~10 s window. One-shot; recall from partial cues; thresholds set by grid search; no k-WTA. Wu & Maass 2025, Nat Commun 16:342, https://doi.org/10.1038/s41467-024-55563-6; code https://github.com/yjwu17/simpleBTSP.

Fit to our model:
- The gate does the selection, so CA1 does not need to find its own winners from a flat drive.
- Implementation as a Python hook (like the covariance hooks): at the fact's wake window, draw a gate set per fact, raise weights from active CA3 cells to gated cells.
- Honest limit: in Wu & Maass the gate set is random per item. That is a fresh draw, overlap is allowed, and there is no group wiring. But the cells are still chosen by the code, not by the input. Decide with the team whether this counts as "slot-free".
- A less arbitrary gate: plateau probability tied to EC input plus local inhibition (Bittner 2015; Rolotti 2022). That brings back the need for mechanism 1 or 2.

### 3.4 Competitive Hebbian learning at Schaffer

- Treves & Rolls 1994 give a quantitative theory of the hippocampus (CA3 storage, CA1 recoding). Hippocampus 4:374, https://doi.org/10.1002/hipo.450040319. I could not confirm from the text that it models CA1 as a competitive network with normalised Hebbian weights.
- Cutsuridis et al. 2010 store patterns with STDP at Schaffer AMPA synapses (see 3.2).
- Fit: our Schaffer STDP hook (`build_schaffer_stdp_hook`, line 3792) is a delay-matching rule for a timing code. It has no weight normalisation and was built for another goal. Competitive learning needs winners first (mechanism 1), and several presentations per fact.

### 3.5 Allocation by excitability

- Raising excitability biases which lateral amygdala neurons join a memory; activating them alone retrieves the memory. Yiu et al. 2014, Neuron 83:722, https://doi.org/10.1016/j.neuron.2014.07.017.
- Engrams compete; events within about 6 h share neurons; excitability decides linking. Rashid et al. 2016, Science 353:383, https://doi.org/10.1126/science.aaf0594 (PMC6737336).
- In CA1, contexts 5 h apart share more cells than contexts 7 days apart; older mice with lower CA1 excitability lose this. Cai et al. 2016, Nature 534:115, https://doi.org/10.1038/nature17955 (PMC5063500).
- CREB allocation also holds in dentate gyrus (Park et al. 2016, Neuropsychopharmacology, https://doi.org/10.1038/npp.2016.73) and insular cortex (Sano et al. 2014, Curr Biol 24:2833).
- Model with excitability plasticity, dendrites and STC links memories across time. Kastellakis, Silva & Poirazi 2016, Cell Rep 17:1491 (PMC5149530).
- Fit: an excitability bias is the same for every fact in a time window. It adds fact-independent contrast, so the same cells win for all facts. That is the opposite of what we need. We already have `--het 0.30`. Use it only to explain linking, not to separate facts.

### 3.6 Existing spiking models with sparse CA1 and no assigned groups

- Cutsuridis et al. 2010 (NEURON, ModelDB 123815): sparse CA1, but the EC pattern names the CA1 cells.
- Bezaire et al. 2016 (full-scale CA1, NEURON): theta mechanisms, not memory codes.
- Wu & Maass 2025 (threshold units, not spiking): one-shot BTSP code.
- Trujillo & Eliasmith 2014, spiking LIF CA3/CA1/EC (PMC4125099): binding by the Neural Engineering Framework, not by competition.
- I found no public NEST or Brian2 model with EC → CA3 → CA1 that forms sparse, fact-specific CA1 codes without assigned groups.

## 4. Ranking by fit to our model

1. **Mechanism 1, feedback E%-max (SAFE).** No new pathway; only weights and in-degrees of existing CA1 populations; opt-in flags; S0 unchanged. It addresses the cause found in §141/§142 (no competition). Pilot: the §142 gate on seed 2222, then fresh seeds, then 12%.
2. **Mechanism 2, EC → CA1 teacher + covariance Schaffer.** Best anatomical fit and reuses our covariance code. Do it after 1 passes; it fails for the same reason as §142 if CA1 stays dense.
3. **Mechanism 3, BTSP with a random gate (UNEXPECTED).** Bypasses the CA1 competition problem fully and gives one-shot writing. Risk: it may be judged as slots by another name. Good as a control too: it shows the upper bound of a CA1 return path when the CA1 code is ideal.
4. Mechanism 4, competitive Hebbian learning: only after 1, and slow.
5. Mechanism 5, excitability: not a fix for specificity.

## 5. Could not verify

- Per-type CA1 interneuron counts (PV basket, CCK basket, O-LM...) from Bezaire & Soltesz 2013: the PMC page and eLife PDF did not load; only the totals (311,500 / 27,240) are verified.
- Number of CA1 pyramidal inputs onto one PV basket cell (local vs Schaffer share): not found in a loaded primary source.
- Whether Treves & Rolls 1994 models CA1 as a competitive network: not confirmed from the text.
- Hasselmo, Bodelón & Wyble 2002: only abstract and excerpts read (citation and DOI verified).
- Priestley et al. 2022: whether they measured plateau probability directly (a COSYNE abstract proposes it; the journal abstract says novelty raises the effective learning rate).
- Treves & Rolls 1994 DOI and Kastellakis 2016 page numbers (17:1491): taken from memory, not resolved; volume/issue/pages verified only for Treves & Rolls (4(3):374–391).
- Most papers were read at abstract level; full-text details (methods, numbers) beyond the quoted points are not checked.
- Code for Ketz et al. 2013 (old link grey.colorado.edu) and for C-HORSE: not checked; may be offline.
- Whether a spiking E%-max works with a CA3 population burst: no source tests this; it is the main open risk of mechanism 1.
