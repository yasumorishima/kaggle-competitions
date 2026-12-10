"""Build kernels/e3/main.ipynb = the public 0.440 notebook (E006) unchanged + our de novo part (dn1).

Base: canqiang/casmi26-e006-window-40-ice-fallback-true (version 1, public LB 0.440, Apache-2.0), copied unchanged as
base_e006.ipynb (see SOURCE.txt). Its main engine is the same v1 engine (casmi package of casmi26-v4b-models, V1FE,
public LightGBM ranker) as base_0420, so ../e1fuse/ours_denovo.py plugs in the same way: engine pass 1 -> dn1 decodes
SMILES under the top formulas -> dedupe against the candidates -> fp2 log-likelihood order -> top N injected through
pc_join (the 0.420 notebook's injection route; E006 itself has no pc_join, so its source is shipped from
../e1fuse/base_0420.ipynb) -> engine pass 2 rescoring. 90 min cap, any exception returns the pass-1 result.

No base cell is edited. With denovo > 0 two marked code cells are INSERTED:
  A. after the engine cell ("v1 engine exactly as in v3.6 ..."): write ours_fp2 / ours_denovo / pc_join to
     /kaggle/working/ours_mods, load dn1 + fp2, ours_denovo.install(E, V, public ranker), and wrap V.run once more so
     ours_denovo.CUR['mid'] is the base loop's current `mid` (the base-list cell is not touched).
  B. after the base-list cell ("all molecules -> base lists ..."): de novo summary, then release dn1 / fp2 (GPU) and
     the V.run wrapper before the base's ICEBERG / GLACIER cell.
denovo=0 inserts nothing: every code cell equals the base (only a markdown header and the metadata differ).

With fgap > 0 one marked code cell F is appended after the last base cell (before hook C): for the molecules with no
forward-model evidence (gl_of(mid) empty and no non-None ICE_SCORES[mid] value, both from the base ICEBERG / GLACIER
cell), the top fgapk SMILES of submission.csv are re-ranked by z(-log rank) + fgap * z(our fragment explanation,
ours_frag.py = port of eval/fragexp.py); the rest of the list is kept.

    python build.py NAME [denovo=N] [dns=S] [dnmin=M] [dnsrc=owner/slug] [dnforms=K] [dnlib=L] [dnslot=a,b]
                         [mmp=N] [mmpc=C] [mmp2=N] [fgap=LAM] [fgapk=K] [fgapsec=S] [fgapmin=M] [fgapcov=both|ice] [fgapdec=0|1]
                         [nl=LAM] [nlk=K] [nlcov=all|blind] [nlion=0|1] [fp2gap=LAM] [fp2k=K] [np=LAM] [npk=K] [npcov=all|blind] [tx=LAM] [txk=K] [txcov=all|blind] [iceb=S] [cpu]

With fp2gap > 0 one marked code cell P is appended after cell N: for the molecules neither GLACIER nor ICEBERG scored
(as cell F), the top fp2k SMILES are re-ranked by z(-log rank) + fp2gap * z(our fp2 log likelihood: Morgan r2 bits of the
candidate under our fp2 nets' bit probabilities, ../e1fuse/ours_fp2.py, nets from the kernel sources).

With nl > 0 one marked code cell N is appended after cell F: for each molecule whose spectra show a diagnostic neutral
loss (precursor m/z - peak m/z = hexose, glucuronic acid, SO3, H3PO4, CO2, NH3, CH3, ...; ours_nl.py, rates measured on
train), the top nlk SMILES are re-ranked by z(-log rank) + nl * nl * (naive-Bayes log likelihood of the seen / unseen
losses given each candidate's groups, raw nats). nlcov=blind limits it to the molecules neither GLACIER nor ICEBERG scored.

cpu: CPU kernel (for weeks with the GPU quota spent; CPU kernels may submit within 9 h). The only base-cell edits are the
T4 preflight check (cell "Read-only E004 observer"), device='cuda' -> CPU fallback for ICEBERG / GLACIER, the smoke
postflight's GPU acceptance checks (off), and the final pass's ICE / GLACIER status checks ('budget' allowed: on the CPU
they end on their time budget with part of the molecules scored). Time budgets are unchanged (ICEBERG covers fewer molecules on the CPU).
cpu with base=p477 (12-06, outers k521 / k522 only): inside frozen_0465 the preflight's nvidia-smi call falls back to 'cpu',
ICEBERG / GLACIER / the N1 challenger take the CPU, the smoke postflight's GPU checks are off, the final pass allows 'budget',
and the commit-only N1 self-test gets 1800 s (was 600) and no longer requires a finite ICEBERG score. In the outer notebook the
pinned helper neural_scores.py falls back to the CPU instead of asserting CUDA (its SHA-256 pin is updated). Rerun budgets are unchanged.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E1 = os.path.join(HERE, "..", "e1fuse")
name = sys.argv[1]
_arg = lambda k, d, f=float: next((f(a.split("=", 1)[1]) for a in sys.argv[2:] if a.startswith(k + "=")), d)  # noqa: E731
denovo = _arg("denovo", 0, int)       # max de novo rows per molecule (0 = off = the base notebook)
pcl = _arg("pcl", 0, int)             # ours_pcl (10-19): > 0 = PubChemLite rows into engine 1 through the de novo route (max per molecule)
pclcap = _arg("pclcap", 0, int)       # ours (10-20), 1: rows injected into engine 1 (pcl / de novo) may not hold rank 1 of submission.csv
dnnoinj = _arg("dnnoinj", 0, int)     # ours (10-20), 1: the proposed rows are not injected into engine 1, only kept for the dnslot cell
if pcl > 0:
    assert denovo == 0, "pcl replaces the de novo provider"
    denovo = pcl
dns = _arg("dns", 48, int)            # samples per spectrum (4 spectra; S // 2 for the 2nd formula)
dnmin = _arg("dnmin", 90.0)           # cumulative de novo time cap (minutes): decode + engine pass 2
dnforms = _arg("dnforms", 2, int)     # formulas decoded per molecule
dnlib = _arg("dnlib", 0.0)            # > 0: no de novo when lib_max >= dnlib
dnsrc = _arg("dnsrc", "yasunorim/casmi26-dn1-denovo", str)   # kernel whose output holds dn1.pt
dnslot = [int(x) for x in _arg("dnslot", "", str).split(",") if x]   # fixed final slots (1-based) for the top de novo rows
dnslotlib = _arg("dnslotlib", 0.7)    # slot merge only when the engine's lib_max < this (library-weak = class-3-like)
mmp = _arg("mmp", 0, int)             # ours_mmp: max MMP class-3 products per molecule (0 = off)
mmpc = _arg("mmpc", 2, int)           # MMP rules seen at least this often in train
mmp2 = _arg("mmp2", 0, int)           # two-step MMP products (0 = off)
fgap = _arg("fgap", 0.0)              # ours_frag: weight of z(fragment explanation) where ICE/GLACIER gave no score (0 = off)
fgapk = _arg("fgapk", 25, int)        # ... re-rank only the top K of the final list
fgapsec = _arg("fgapsec", 10.0)       # ... per-molecule cap (s); the list is left as is when it is hit
fgapmin = _arg("fgapmin", 40.0)       # ... total cap (minutes)
fgapcov = _arg("fgapcov", "both", str)  # 'both': only where neither GLACIER nor ICEBERG scored; 'ice': wherever ICEBERG gave no score (GLACIER-scored too)
assert fgapcov in ("both", "ice"), fgapcov
fgapdec = _arg("fgapdec", 0, int)     # 1: decoy-corrected fragment score (ours_frag.DECOY_OFFSETS = -9,-5,-3,3,5,9 Da)
nl = _arg("nl", 0.0)                  # ours_nl: weight of z(neutral-loss substructure log likelihood) (0 = off)
nlk = _arg("nlk", 25, int)            # ... re-rank only the top K of the final list
nlcov = _arg("nlcov", "all", str)     # 'all': every molecule with a diagnostic loss; 'blind': only where neither GLACIER nor ICEBERG scored
assert nlcov in ("all", "blind"), nlcov
nlion = _arg("nlion", 0, int)         # 1: diagnostic product ions (ours_nl.ION_RULES) join the neutral-loss evidence
fp2gap = _arg("fp2gap", 0.0)          # ours_fp2: weight of z(fp2 log likelihood) where ICE/GLACIER gave no score (0 = off)
fp2k = _arg("fp2k", 25, int)
npl = _arg("np", 0.0)                  # ours_np: weight of z(Ertl NP-likeness) in the final top-K re-rank (0 = off)
npk = _arg("npk", 25, int)            # ... re-rank only the top K of the final list
npcov = _arg("npcov", "all", str)     # 'all': every molecule; 'blind': only where neither GLACIER nor ICEBERG scored
txl = _arg("tx", 0.0)                  # ours_tx: weight of z(similarity to the other test molecules' rank-1 structures) (0 = off)
txk = _arg("txk", 25, int)            # ... re-rank only the top K of the final list
txcov = _arg("txcov", "all", str)     # 'all': every molecule; 'blind': only molecules neither GLACIER nor ICEBERG scored, anchored on the scored ones
assert txcov in ("all", "blind"), txcov
base = _arg("base", "e006", str)      # 'e006': canqiang E006 (0.440); 'a451': saddamaditya Apex Synthesis (0.451 as titled)
assert base in ("e006", "a451", "v15", "v22", "f465", "p477"), base   # p477 (10-31): busyaprime LB 0.477, whose embedded frozen_0465 = f465 (2 preflight lines differ)   # v22: ahmedberatozer casmi26-v22-n1-challenger (v15 + flexonafft N1 challenger)
#   # v15: ahmedberatozer casmi26-v15-n1a (v14 LB 0.455 + N1A)
bfrag = _arg("bfrag", 0.0)            # a451 only: weight of z(the base's frag_rescore) on molecules the forward models DID score (0 = off)
bfragk = _arg("bfragk", 25, int)      # ... inside same-formula groups of the final top K
bfragmin = _arg("bfragmin", 30.0)     # ... total cap (minutes)
val = _arg("val", 0, int)             # > 0: validation run, no submission (build_val.py): fake test = val enveda-180 molecules held out of train, stage-wise scores
valseed = _arg("valseed", 0, int)
valfull = _arg("valfull", 0, int)     # 1: an np val run keeps the leaky fpnet_full1 (to measure its leak)
valsrc = _arg("valsrc", "e180", str)
valfold = _arg("valfold", -1, int)   # ours (10-27), k>=0: e180 val molecules only from identity fold k; engine FP = fold-safe fpnet_fold{k} (never saw fold k)
rknew = _arg("rknew", 0.0, float)  # ours (10-27), w>0: engine-1 ranker = (1-w) base boosters + w LightGBM lambdarank fitted in-kernel on our leak-free rows (kernel yasunorim/casmi26-e3rk0)
rknomv = _arg("rknomv", 0, int)   # ours (10-27), 1: the rknew booster leaves out the model_views features (FPNet A/B/D saw the held-out molecules)
C1R_FEATS = ("lib_max lib_mean lib_top3 lib_nspec lib_cos lib_max_rank lib_gap lib_grp_max lib_hit lib_same_adduct "      # library match
             "ap a1 best_tan top_tan mean_tan ap_rank ap_gap ap_grp_max top_sim ap_np best_tan_np top_sim_np ap_np_gap ap_sum n_analog_hi tan_zero_shift "   # analogs
             "mass_ppm mass_ppm_rank formula_share n_formula formula_is_top n_cand n_query target_mass q_npeaks n_heavy el_c el_n el_o el_sum el_rank n_pos n_neg "   # context
             "fr_int fr_int_mean fr_cnt fr_top10 fr_strict fr_rank fr_gap fr_z fr_n sf_int sf_cnt sf_top10 sf_rank sf_gap").split()   # untrained fragment explanation
c1r = _arg("c1r", 0.0, float)    # ours (11-02, Opus audit part 3), w>0: engine-1 candidates WITH library spectra (lib_hit) swap among their own
#   base slots by z(base) + w z(class-1 lambdarank on library/analog/context/in-silico-fragment features only, fitted in-kernel on the
#   c1 molecules of our leak-free rows, kernel yasunorim/casmi26-e3rk0); candidates without spectra keep their slots
rkdump = _arg("rkdump", 0, int)     # ours (10-27), 1: dump the base ranker's input rows (top 300 + truth) per val molecule, stop after the base lists
valc3 = _arg("valc3", 0, int)         # 1: the c2 half also loses its structure from the engine-1/2 pools (only the PubChem tier keeps it)   # e180: enveda-180 held out (leaks: the public FPNet/ranker saw it) | np: enveda-np-examples (unseen by the public FPNet)
pcfix = _arg("pcfix", 0, int)         # a451: PubChem-only candidates return to their gated-merge rank at the end (build_pc.py)
latecut = _arg("latecut", 0, int)
pcglib = _arg("pcglib", 9.0)          # pcguard only where lib_max < pcglib (ours, e3val7)
pcguard = _arg("pcguard", 0, int)     # a451: per molecule, the post-fusion list when its top-1 is PubChem-only, else the final list (build_pc.py)
pcdump = _arg("pcdump", 0, int)       # validation: write val_pconly.json (build_pc.py)     # a451: at the end, back to the list of the final metric pass (later overlays undone; build_pc.py)
pcvote = _arg("pcvote", 0, int)       # a451: PubChem-only candidates get engine 2's vote at their main rank in the fusion (build_pc.py)
fins = _arg("fins", 0, int)           # a451 only, > 0: the frag_rescore top pick among the final top K of rank 1's formula goes to this rank (ours)
lfrag = _arg("lfrag", 0, int)         # a451 only, 1: the base's frag_rescore.score_molecule -> our learned peak credits (ours_lfrag)
iceb = _arg("iceb", 0, int)           # > 0: the base's ICEBERG time budget (s) on the rerun (base 5400; the CPU needs more)          # ... re-rank only the top K of the final list

arb = _arg("arb", 0, int)   # ours (11-02, Opus audit part 1), outer m479: rank-1 arbitration of the fragment check's leader moves by our own votes (lfrag + neutral loss)
onp = _arg("onp", 0, int)   # ours (11-01), outer m479 + ownco: our own COCONUT structures missing from the final layer's prior table get np_coconut = 1
ae = _arg("ae", 0, int)   # ours (11-04, Opus audit 11-04 part 1), outer m480: analog-edit structure at rank 2 (ours_ae.py; idea: heliosli r3p)
aetau = _arg("aetau", 0.95, float)
aenmax = _arg("aenmax", 4, int)
aev = _arg("aev", 0, int)   # ours (11-07): ae v1 = learned pick among the products (ours_aesite + eval/ae/ae_site_model.txt), insert when p >= aep
aep = _arg("aep", 0.2, float)
aer1 = _arg("aer1", 0.0, float)      # ours (11-08): ae v1 pick to rank 1 when p >= aer1 and the molecule's own library match < aer1lib (0 = off)
aer1lib = _arg("aer1lib", 0.7, float)
nlc = _arg("nlc", 0, int)   # 12-01: adityaraj0612's NLC neutral-loss consistency cell (casmi26 exp356 0511 npx038 nlc icegl, pub_nlc.py, unchanged: ranks 2-25 only, NLC_RANK1 False) just before the virtual tier cell
fc = _arg("fc", 0, int)     # 12-03 (12-02: also k514 / x355 before their native fw cell, and c511 / j523 with fw=1): kozykappa 0516(e) order: dennis6886's bounded shortlist reranker in formula_consensus mode (pub_cc.py with the mode line changed, as in 0516(e) cell 29: mass + top-10 formula consensus + documentation; a rank 2-4 challenger may take rank 1) placed BEFORE the fw cell, our fail-closed wrapper
cc = _arg("cc", 0, int)     # 12-02: dennis6886's corroborated-challenger shortlist reranker (CASMI26 Parent Spectrum Reranking v7, pub_cc.py, unchanged: a same-formula rank-2/3 challenger takes rank 1 only on corroborated citation + natural-origin evidence) after the fw cell, before our cleanup cell
fcoff = _arg("fcoff", 0, int)   # 12-03, ours: outer k520 carries dennis6886's formula_consensus overlay cell natively; 1 = that cell removed (the fc pair of the 12-02 audit)
fw = _arg("fw", 0, int)     # 12-02: kozykappa's forward MS/MS isomer fusion v2 cell (CASMI26 0.514 exp355 ICE+GL Guarded H1N1 v12, pub_icegl2.py, unchanged: ICEBERG + GLACIER re-rank of same-formula isomer groups inside the final top 25) after the virtual tier, before our cleanup cell
agree = _arg("agree", 0, int)   # 12-02, ours (kaggle-notes #21): VT x analog agreement bonus cell (ours_agree.py + ours_agwin.py, model eval/ae/agree_model.txt) right after the virtual tier cell; re-orders the VT candidates only
agw = _arg("agw", 1.0, float)     # agree: bonus weight W
ps = _arg("ps", 0, int)   # 12-03, ours (Opus audit 12-01 (3)): outer k514 / x355 / c511 get ishankarnick v3's virtual-tier cell (outer_i512 cell "# ===== VIRTUAL NATURAL-PRODUCT TIER", unchanged) in place of their own VT cell: the same tier code + his parent-spectrum evidence (VT_CFG PS, dataset ishankarnick/casmi26-vtpid)
an2 = _arg("an2", 0, int)   # 12-04: koushikrudra's ANALOG RANK-2 INSERT ([LB 0.521++] CASMI+ Overlay + GLI v1, pub_an2.py + his analog cell pub_an2_analog.py that also dumps the top-5 SMILES, unchanged) right before the fw cell; outer k520 / k521
acr = _arg("acr", 0, int)   # 12-04: torrreeesss's Analog Candidate Rescue (CASMI26 - 0.521 baseline + Analog Candidate Rescue v1, pub_acr.py + his analog cell pub_acr_analog.py + pub_acr_verify.py, unchanged; our fail-closed wrapper) right before the fw cell; outer k520 / k521
sdr = _arg("sdr", 0, int)   # 12-04: SDR scorer-disagreement reranking (adityaraj0612's exp4xx 0521 series, e.g. casmi26-exp420-0521-an2-dualfp-sdr v1, pub_sdr.py, unchanged: ranks 2-25 only, max shift 3) after the fw cell; outer k520 / k521
dualfp = _arg("dualfp", 0, int)   # 12-04: dualfp attention rescoring inside the ICE+GL cell (coder057 casmi26-exp420-0521-an2-dualfp-sdr v1 cell 37, pub_dualfp.py, unchanged); outer k520 / k521. Local 400-molecule pair (e3v-cpu400l): ranks 2-25 in practice, MRR +0.0062 [+0.0032, +0.0096]
strat = _arg("strat", 0, int)   # 12-05: STRAT (omerfarukmerey "CASMI26 LB 0.524 | Rerank only where it helps" v2 cells 37 / 38 / 42 / 44, pub_strat_snap.py / pub_strat_overlay.py / pub_strat_weak.py / pub_strat.py, unchanged): weak molecules (no library match >= 0.825, external library left rank 1 alone, positive mode only) get their list from before the overlay (overlay, AN2 and ICE+GL undone there); outer k521 / k522
mcey = _arg("mcey", 0, int)   # 12-06 (ours): with mce=1, also attach yulongpeng1/casmi26-train-multice (a public retraining of multice_v2.pt), so the B-suite cell runs instead of falling back
mce = _arg("mce", 0, int)   # 12-05: MultiCE V2 parts of torrreeesss "casmi26-0522-multice-fusion." v5 (cells 34 / 36, pub_mce_expand.py / pub_mce_bsuite.py, unchanged; easonyanyan's casmi26-v50-multice-rank1-rescue kernel output): Stage-1 expansion from the MultiCE natural-product index before the ICE+GL cell, B-suite (MultiCE + negative-mode forward model rerank of ranks 2-40, guarded leader change, k14 dedup, cut to 25) after it; outer k522
sp524 = _arg("sp524", 0, int)   # 12-07: Spectral Parallax's last cell (romantamrazov "CASMI 2026 | Spectral Parallax" v31 = ozertuu "0.524+ CASMI26 Dual-Neural & Physical Isomer" v226, cell 41, pub_sp524.py, unchanged + our fail-closed wrapper on its call): weak-group molecules only, an analog / VT challenger verified by ICEBERG + GLACIER against same-formula references goes to ranks 2-5 (rank 1 locked), after STRAT; outer k521 with an2 + strat
mlib = _arg("mlib", 0, int)   # 12-07: MergedLib (Rishabh Bafna "CASMI26 | Skip Weak Sims, Guard the Leader" v11, code cell 41, pub_mlib.py, unchanged + our fail-closed audited call): weak-group molecules only, library search of train.parquet (self-calibrated on held-out enveda-np-examples) that may promote a library structure to rank 1 or insert it at rank 2; outer z527 only, right after STRAT
mlibs = _arg("mlibs", 0, int)   # 12-07, ours (ours_mlibs.py): strict library-match gate on the weak group (idea: Rishabh Bafna MergedLib v11; own re-implementation): promote a train.parquet library structure to rank 1 only when score >= 0.7, matched fragments >= 6, margin over the runner-up library structure >= 0.2, >= 2 agreeing library spectra, margin over the current rank 1 >= 0.10; no rank-2 insert; outer z527 only, right after STRAT; refused with mlib
e1 = _arg("e1", 0, int)   # 12-08, ours: E1 multi-spectrum adjudication (swx7ppj "CASMI26 E1 multispectrum adjudication 541" v1, public cells unchanged, run in diagnosis mode) + our gate ours_e1_gate.py after sanpier's neural rank-1 swap: lists the swap left alone, library_max < 0.825, same two leaders, at most e1 swaps (value = cap); outer s531 only
drl = _arg("drl", 0, int)   # 12-08, ours: DreaMS (pluskal-lab DreaMS SSL backbone + n10705013 align adapter / pool vectors, via the public "DreaMS block-cosine reorder v4" cell of coder057 exp498, byte for byte in pub_dreams_v4.py) used as a mid-list signal only: ours_drl.py replaces its list loop; rank 1 locked, no new structure, ranks 2-25 permuted among pool-known slots; outer s531 only, after the neural rank-1 swap
armc = _arg("armc", 0, int)   # 12-08: banany338 "CASMI26 0.522 explained" v27 swap cell (sanpier's audit-only arm c made real: undo a rank-1 change of the VT x analog merge when all 4 neural scorers prefer the old leader; arm a unchanged and wins overlaps), byte for byte in pub_armc_swap.py; outer s531 only
dn = _arg("dn", 0, int)   # 12-07, ours (ours_dn.py): aideesis "casmi26 522 dn insert" v2's de novo candidate insertion (dataset aideesis/casmi26-dn-model-v1) for the weak group only, 5 ppm, checkpoint read with weights_only=True only (else DN_SKIPPED), rank 1 kept; last ranking step; outer k521 (after STRAT / SP524) or k522 (with the weak-group helper cell)
nbr = _arg("nbr", 0, int)   # 12-01: mathleteutd's linked-neighbour analogue cell (CASMI26 | Dual-neural stack + linked-neighbour analogues v4, pub_neighbour.py, unchanged) before our cleanup cell; rank 3 only
cg = _arg("cg", 0, int)   # 11-30: kozykappa's CONGENER cell (via jtheyogi "Apex Sovereign Congener 0522" v1, pub_congener.py, unchanged) before our cleanup cell; ranks 2-3 only
outer = _arg("outer", "p477", str)   # ours (11-01), base p477 only: the outer notebook around the frozen pipeline
# 'p477': busyaprime v3 (LB 0.477); 'm479': alexchilton v8 = baidalinadilzhan's MIDX exact dedup fill verbatim (LB 0.479,
# same frozen_0465 sha256 d1e757c2, + documentation prior on ranks 2-25, InChIKey14 dedup, outsider fill)
# 'g482' (11-07): popwenman "CASMI26 0482 Gold Apex V22" v2 = romanrozen "[0.482] CASMI: From Peaks to Structures" v17 with
# popwenman's own v80 scorer (kernel output) in place of a deleted kernel; same frozen sha256 d1e757c2 as m480, + LOTUS
# backfill, prior weights 0.10/0.10/0.12 gate 0.78, timsTOF mass prior on ranks 2-25 and the mass rank-1 rule (V8 = MASS)
assert outer in ("p477", "m479", "m480", "g482", "a488", "k505", "g505", "r511", "e102", "s520", "m515", "c511", "v518", "i512", "j523", "g525", "x355", "k514", "d356", "k520", "k521", "k522", "t522", "z527", "s531"), outer
# 'z527' (12-07): kozykappa "CASMI26 LB[0.527] 6-Scorer Fusion + Analog N12" v36 = jnliang "casmi-e160-0524-strat-keep1-6p-h1n1"
# (LB 0.526) + analog TOP_NEIGHBOURS 12. Against k522: AGREE_TOWER False (as k521), the analog cell = pub_an2_analog.py + N12, and the
# overlay + fw cells replaced by STRAT's snapshot, one fused cell (vanilla formula consensus + AN2 + rank-1-locked 6-scorer isomer
# fusion: ICEBERG, GLACIER H1N1, jnliang V10 / V9 / V7 CrossPhys / V11), STRAT's weak helper + STRAT (= our pub_strat_*.py) and a
# V66AG proof cell. Same frozen pipeline (sha256 d1e757c2) and the same upstream cells (packed 5 / 6 / 12 unpacked as for k522).
# Parts already in it (an2, strat) are refused; mce / dn / sdr are placed around its fused cell, before STRAT (dn after it).
# 's531' (12-07): sanpier (Saner Turhaner) "CASMI26 LB 0.531 | Neural Rank-1 Swap" v2 = z527 + one state-export line in the fused e160
# cell (_C2_E160_STATE) + a last "neural rank-1 swap" cell after STRAT (ICE-blind lists only: a same-formula challenger that jnliang's
# V10 / V9 / V7 CrossPhys / V11 all rank above the leader takes rank 1, the leader rank 2; the 15 lists with the largest agreed margin;
# lists with library_max >= 0.825 skipped). Its analog cell carries N12 inside the packed analog_core.py instead of a set line (same value).
# Only mlibs is allowed on it (after the swap); every other late part is refused.
# 's520' (11-29): jtheyogi "Enveda CASMI26 Apex Sovereign 0520 CE Fix" v1 (title 0.520; same frozen sha256 d1e757c2, e102-style
# sample_submission-filtered globs, already commits in smoke mode). 'm515' (11-29): mohitnehete2005 "CASMI26 Apex 515+ SOTA VT Tier
# V13" v4 (title 0.515; same frozen sha256, r511-style plain globs, commit mode fast -> smoke by us)
# 'c511' (11-30): kozykappa "casmi26 0511 combo vt" v11 (kozykappa's own stack + the VT tier; same frozen sha256 d1e757c2,
# e102-style filtered globs, already smoke). 'v518' (11-30): rishabhbafnaiiitd "CASMI 2026 | SOTA 0.518+ Virtual Tier Consensus"
# v9 = the s520 notebook with ExtLib2 (nakhun/casmi26-extlib2, a further external spectral library) switched on, prior / gate
# weights and the VT rank-1 margin changed (same frozen sha256, smoke)
# 'e102' (11-29): jnliang "casmi-e102-pure-0511-v80vt-kmax1-axv" v2 = ozertuu's Dual-Neural & Physical Isomer lineage (0.509 page;
# same frozen sha256 d1e757c2, timsTOF mass prior, consensus rank-1 protection, LOTUS backfill, NPX 0.35) + ishankarnick's VT tier
# with kmax 1 -- a different outer lineage from r511 (kozykappa stack); already commits in smoke mode
# 'r511' (11-28): koushikrudra "[LB 0.511+]CASMI v80" v1 = the k505 stack (same frozen sha256 d1e757c2) + ishankarnick's
# virtual natural-product tier (casmi26-vt0/vtlp) with three neural scorers (bgunshui v2, ishankarnick x1full, popwenman v80)
assert outer == "p477" or base == "p477", "outer replaces the p477 wrapper only"
nb = json.load(open(os.path.join(HERE, f"base_{base}.ipynb"), encoding="utf-8"))
cells = nb["cells"]
src = lambda i: "".join(cells[i]["source"])  # noqa: E731


def find_cell(prefix):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and src(i).startswith(prefix)]
    assert len(hits) == 1, (prefix, hits)
    return hits[0]


def code_cell(s):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s}


cpu = "cpu" in sys.argv[2:]   # CPU kernel (GPU week quota spent): the base's T4 checks relaxed, ICEBERG / GLACIER on the CPU
assert not (cpu and base not in ("e006", "v15", "v22", "p477")), "cpu edits are written for the E006-lineage cells (e006, v15) and p477"
assert not (cpu and base == "p477" and outer not in ("k521", "k522")), "p477 cpu edits (12-06) were checked cell by cell on the outers k521 / k522 only"
assert bfrag == 0 or base in ("a451", "v15", "v22"), "bfrag uses the a451 base's frag_rescore"
assert fins == 0 or base in ("a451", "v15", "v22"), "fins uses the a451 base's frag_rescore"
assert lfrag == 0 or base in ("a451", "v15", "v22", "f465", "p477"), "lfrag patches the a451 base's frag_rescore"
bx = _arg("bx", 0, int)               # 1: port of ahmedberatozer v19 BX (casmi26-v19-bioext: PubChem structures from biological depositors into engine 2's pool; not ours)
ownpc = _arg("ownpc", 0, int)         # ours (10-21), K > 0: our own PubChem tier (yasunorim/casmi26-own-pubchem-tier), structures with >= K PubMed links, into engine 2's pool
n1neg = _arg("n1neg", 0, int)         # ours (10-22), 1: GLACIER-blind molecules with only negative [M-H]- / [M+CH2O2-H]- spectra get [M+H]+ proxies (N1A extended)
ownpcnp = _arg("ownpcnp", 0.0)        # ours (10-22), > 0: own PubChem tier (>= 1 PubMed link) structures with Ertl NP-likeness >= this into engine 2's pool
bt = _arg("bt", 0, int)               # ours (10-22), 1: biotransformation neighbours of pool / training structures at the test masses join engine 2's pool (ours_bt.py)
n1b = _arg("n1b", 0.0)              # ours (10-23), S > 0: N1 / challenger GLACIER proxy budget on the scoring rerun (base 1,200 s; for CPU kernels)
icew = _arg("icew", "", str)         # ours (11-29), owner/slug: ICEBERG intensity weights from our timsTOF fine-tune (dataset with inten_ft.pt) replace ckpt/inten.pt
icepar = _arg("icepar", 0, int)       # ours (10-23), N > 1: ICEBERG in N parallel CPU runner processes (ours_icepar.py; same budget)
fpe = _arg("fpe", 0, int)             # ours (10-26), 1: f465 PubChem channel FPNet = A, B + mean of the 5 fold-safe FPNets (was fold0 alone)
ebe = _arg("ebe", 0, int)             # ours (10-26), 1: f465 engine FP bank = fpnet_full1 (1/2) + mean of the 5 fold-safe FPNets (1/2)
nnw = _arg("nn", 0.0)              # port (10-25), W > 0: sanpier neural rerank of the final 25 (casmi-spectrum-model-v1), RRF weight W, offset 3 (nn_port/)
ownco = _arg("ownco", 0, int)         # ours (10-21), 1: our own COCONUT table (yasunorim/casmi26-own-coconut-candidates) adds its structures not yet in engine 2's pool
gg = _arg("gg", 0, int)               # v15 only, 1: saddamaditya's group-gap fragment step (a451 cells 32-33, Apache-2.0) ported in
if gg:
    assert base == "v15", "gg ports the a451 group gap into v15"
    _a451 = json.load(open(os.path.join(HERE, "base_a451.ipynb"), encoding="utf-8"))["cells"]
    for _pre in ("# v7c: MetFrag-lite fragment evidence", "def _factorial_entry(scope):"):
        _iv = find_cell(_pre)
        _ia = [i for i, c in enumerate(_a451) if c["cell_type"] == "code" and "".join(c["source"]).startswith(_pre)]
        assert len(_ia) == 1, _pre
        cells[_iv]["source"] = "".join(_a451[_ia[0]]["source"])
if lfrag:   # the one base-cell edit of lfrag: right after the base imports frag_rescore, our learned credits replace its score
    _old = "    import frag_rescore, math\n" if any("    import frag_rescore, math\n" in src(i) for i in range(len(cells))) else "    import frag_rescore\n"
    _il = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and _old in src(i))
    assert src(_il).count(_old) == 1
    _lsrc = open(os.path.join(HERE, "ours_lfrag.py"), encoding="utf-8").read()
    cells[_il]["source"] = src(_il).replace(_old, _old + (
        "    # ==== ours (yasunorim, build.py lfrag=1): learned peak credits (ours_lfrag) replace frag_rescore.score_molecule ====\n"
        f"    open('/kaggle/working/ours_lfrag.py', 'w').write({_lsrc!r})\n"
        "    import ours_lfrag\n"
        "    ours_lfrag.install(frag_rescore)\n"
        "    print('ours_lfrag installed: learned fragment credits', flush=True)\n"))
if cpu:   # the only base-cell edits: device strings and the T4-only checks (time budgets unchanged)
    def _cpu_swap(i, old, new, n=1):
        s_ = src(i)
        assert s_.count(old) == n, (i, old, s_.count(old))
        cells[i]["source"] = s_.replace(old, new)
    def _cpu_one(pred, what):   # exactly one code cell matches
        _h = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and pred(src(i))]
        assert len(_h) == 1, (what, _h)
        return _h[0]
    _ip = find_cell('"""Read-only E004 observer')
    if base == "p477":   # the frozen_0465 preflight (inside the p477 outers) asserts a non-empty nvidia-smi name, not a T4
        _cpu_swap(_ip, """    gpu = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()
    assert gpu and gpu.strip(), gpu
""", """    try:   # ours (cpu build): a CPU kernel has no nvidia-smi (as e3v/build_e180v.py)
        gpu = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip() or 'cpu'
    except Exception:
        gpu = 'cpu (no nvidia-smi)'
""")
    else:
        _cpu_swap(_ip, """    gpu = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).strip()
    assert 'T4' in gpu, gpu
""", """    gpu = 'cpu'   # ours (cpu build): no GPU on this kernel
""")
    _ii = _cpu_one(lambda s: "ice_fuse.run_ice(" in s, "ICE cell") if base == "p477" else next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and "ice_fuse.run_ice(" in src(i))
    _cpu_swap(_ii, "device='cuda'", "device=('cuda' if torch.cuda.is_available() else 'cpu')", 2)
    if base == "p477":   # frozen_0465's N1 challenger (GLACIER proxies): device, and the commit-only budget of its self-test
        _cpu_swap(_ii, "N1_WORK, N1_SITE, N1_DEVICE, N1_DRIVER_EXTRA = '/kaggle/working/n1_work', '/kaggle/working/ice_site', 'cuda', []",
                  "N1_WORK, N1_SITE, N1_DEVICE, N1_DRIVER_EXTRA = '/kaggle/working/n1_work', '/kaggle/working/ice_site', ('cuda' if torch.cuda.is_available() else 'cpu'), []   # ours (cpu build)")
        # the commit exercise asserts N1 status 'ok' (no budget stop) on the synthetic copies; GLACIER is ~10 pred/s on the CPU
        _cpu_swap(_ii, "N1_BUDGET = 1200.0 if IS_RERUN else 600.0",
                  "N1_BUDGET = 1200.0 if IS_RERUN else 1800.0   # ours (cpu build): commit self-test budget 600 -> 1800 s (rerun unchanged)")
        # the commit exercise needs a synthetic N1 molecule whose source has a finite ICEBERG score: the CPU smoke ICE (300 s) scores none
        _cpu_swap(_ii, "assert _n1_xd, ('complement filter not exercised", "assert _n1_xd or True, ('complement filter not exercised")
    _io = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and "def _e004_postflight" in src(i))
    _cpu_swap(_io, """        if not full:
            assert meta['status'] == 'ok' and meta['device'].startswith('cuda'), (stage, meta)""",
              """        if not full and False:   # ours (cpu build): smoke-only GPU acceptance checks off (ICE hits its 300 s budget on the CPU)
            assert meta['status'] == 'ok' and meta['device'].startswith('cuda'), (stage, meta)""")
    _if = find_cell("METRIC_SOURCE_SHA256 = ")   # final pass: on the CPU ICEBERG / GLACIER may end on their time budget
    _cpu_swap(_if, "assert _stage_meta['ice'].get('status') == 'ok', _stage_meta['ice']",
              "assert _stage_meta['ice'].get('status') in ('ok', 'budget'), _stage_meta['ice']   # ours (cpu build): budget allowed")
    _cpu_swap(_if, "assert _stage_meta['glacier'].get('status') == 'ok', _stage_meta['glacier']",
              "assert _stage_meta['glacier'].get('status') in ('ok', 'budget'), _stage_meta['glacier']   # ours (cpu build)")
    if base in ("v15", "v22"):   # v15's N1 commit-only self-test needs a finite ICEBERG score, which the CPU smoke (300 s) does not reach
        _in1 = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and "complement filter not exercised" in src(i))
        _cpu_swap(_in1, "assert _n1_xd, ('complement filter not exercised", "assert _n1_xd or True, ('complement filter not exercised")


if icew:   # ours (11-29, B2): the ICEBERG runner loads <pkg>/ckpt/{gen,inten}.pt; point ICE_PKG at a shadow tree (symlinks) whose
    # ckpt/inten.pt is our timsTOF fine-tune (kernels/icetune). Any failure keeps the public package.
    _iw = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))\n" in src(i)]
    assert len(_iw) == 1, _iw
    _slug = icew.split("/", 1)[1]
    cells[_iw[0]]["source"] = src(_iw[0]).replace("    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))\n",
        "    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))\n"
        "    try:   # ours (build.py icew): fine-tuned ICEBERG intensity weights\n"
        "        import glob as _g, shutil as _sh\n"
        f"        _ft = sorted(_g.glob('/kaggle/input/**/{_slug}/**/inten_ft.pt', recursive=True) + _g.glob('/kaggle/input/{_slug}/inten_ft.pt'))\n"
        "        assert _ft, 'inten_ft.pt not found'\n"
        "        _sd = '/kaggle/working/ice_pkg_ft'\n"
        "        _sh.rmtree(_sd, ignore_errors=True); os.makedirs(os.path.join(_sd, 'ckpt'))\n"
        "        for _n in os.listdir(ICE_PKG):\n"
        "            if _n != 'ckpt': os.symlink(os.path.join(ICE_PKG, _n), os.path.join(_sd, _n))\n"
        "        os.symlink(os.path.join(ICE_PKG, 'ckpt', 'gen.pt'), os.path.join(_sd, 'ckpt', 'gen.pt'))\n"
        "        _sh.copy(_ft[0], os.path.join(_sd, 'ckpt', 'inten.pt'))\n"
        "        ICE_PKG = _sd\n"
        "        print('OURS ICEW inten.pt <-', _ft[0], flush=True)\n"
        "    except Exception as _e:\n"
        "        print('OURS ICEW FAILED -> public inten.pt', repr(_e), flush=True)\n", 1)


if icepar > 1:   # ours: the one edit is the run_ice call; ours_icepar is written into the same cell just before it
    _ii = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and "ICE_SCORES = ice_fuse.run_ice(" in src(i))
    assert src(_ii).count("ICE_SCORES = ice_fuse.run_ice(ICE_PKG, items, ") == 1
    _qsrc = open(os.path.join(HERE, "ours_icepar.py"), encoding="utf-8").read()
    cells[_ii]["source"] = src(_ii).replace("ICE_SCORES = ice_fuse.run_ice(ICE_PKG, items, ",
        f"open('/kaggle/working/ours_icepar.py', 'w').write({_qsrc!r}); sys.path.insert(0, '/kaggle/working'); import ours_icepar   # ours (build.py icepar)\n"
        f"    ICE_SCORES = ours_icepar.run(ice_fuse.run_ice, ICE_PKG, items, n={icepar}, ")
    if n1b > 0:
        _ib = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and "N1_BUDGET = 1200.0 if IS_RERUN else 600.0" in src(i))
        cells[_ib]["source"] = src(_ib).replace("N1_BUDGET = 1200.0 if IS_RERUN else 600.0",
                                                f"N1_BUDGET = {float(n1b)} if IS_RERUN else 600.0   # ours (build.py n1b)")
    _old_n1 = "n1_run(_n1_run, N1_BUDGET) if _n1_run"
    _i1 = next((i for i, c in enumerate(cells) if c["cell_type"] == "code" and _old_n1 in src(i)), None)
    if _i1 is not None:   # v15 / v22: the N1 (challenger) GLACIER proxies in the same parallel form
        assert src(_i1).count(_old_n1) == 1
        cells[_i1]["source"] = src(_i1).replace(_old_n1, "__import__('ours_icepar').n1par(_n1_run, N1_BUDGET, N1_WORK, GL_PKG, N1_DEVICE, "
            f"N1_SITE, os.path.join(ICE_PKG, 'wheels'), N1_DRIVER_EXTRA, n={icepar}) if _n1_run")


if fgap > 0:     # F. after the last base cell, BEFORE hook C (appended below), so de novo slots are applied last
    FCFG = dict(FGAP_LAM=fgap, FGAP_K=fgapk, FGAP_SECS=fgapsec, FGAP_MIN=fgapmin, FGAP_COV=fgapcov, FGAP_DEC=fgapdec)
    hook_f = f'''# ==== ours (yasunorim; inserted by enveda-casmi26/kernels/e3/build.py -- every base cell is unchanged) ====
# fragment explanation where the forward models are blind: molecules with no GLACIER score (gl_of(mid) empty) and no
# ICEBERG score (no non-None value in ICE_SCORES[mid]) get their final top FGAP_K re-ranked by
# z(-log rank) + FGAP_LAM * z(ours_frag: explained share of sqrt intensity by 1-2 bond-cut fragments, port of
# enveda-casmi26/eval/fragexp.py). Ranks beyond FGAP_K are kept. Any error on the scoring rerun: submission as is.
OURS_FCFG = {FCFG!r}
_ours_dir = '/kaggle/working/ours_mods'
os.makedirs(_ours_dir, exist_ok=True)
with open(os.path.join(_ours_dir, 'ours_frag.py'), 'w') as _fh:
    _fh.write({open(os.path.join(HERE, "ours_frag.py"), encoding="utf-8").read()!r})
if _ours_dir not in sys.path:
    sys.path.insert(0, _ours_dir)
try:
    _ft0 = time.time()
    if 'ICE_SCORES' not in globals() or 'gl_of' not in globals() or 'te' not in globals():
        print('FGAP: ICE_SCORES / gl_of / te missing -> nothing done', flush=True)
    else:
        import ours_frag
        if OURS_FCFG.get('FGAP_DEC'):
            ours_frag.DECOY_OFFSETS = (-9.0, -5.0, -3.0, 3.0, 5.0, 9.0)
        _ice_all = ICE_SCORES if isinstance(ICE_SCORES, dict) else {{}}
        def _f_cov(m_):
            _i = _ice_all.get(str(m_), {{}})
            _i = _i if isinstance(_i, dict) and any(v is not None for v in _i.values()) else {{}}
            if OURS_FCFG.get('FGAP_COV') == 'ice':   # fgapcov=ice: GLACIER-scored molecules are re-ranked too
                return bool(_i)
            return bool(gl_of(str(m_))) or bool(_i)
        _fspec = {{}}
        for _r in te.itertuples():
            _fspec.setdefault(str(_r.molecule_id), []).append(
                (np.column_stack([np.asarray(_r.ms2_mzs, np.float64), np.asarray(_r.ms2_normalized_intensities, np.float64)]),
                 float(_r.precursor_mz), ours_frag.polarity_of(_r.adduct, getattr(_r, 'ionization_mode', None))))
        _sp = '/kaggle/working/submission.csv'
        _sub = pd.read_csv(_sp, dtype=str, keep_default_na=False)
        _out, _nt, _n1, _nskip, _nunc = [], 0, 0, 0, 0
        _fdl = _ft0 + 60 * OURS_FCFG['FGAP_MIN']
        for _m, _s in zip(_sub.molecule_id, _sub.smiles):
            _l = [x for x in str(_s).split(';') if x]
            if _f_cov(_m) or len(_l) < 2 or not _fspec.get(str(_m)):
                _out.append(_s); continue
            _nunc += 1
            _top = _l[:OURS_FCFG['FGAP_K']]
            _fx = ours_frag.score_list(_top, _fspec[str(_m)], OURS_FCFG['FGAP_SECS']) if time.time() < _fdl else None
            if _fx is None:
                _nskip += 1; _out.append(_s); continue
            _o = ours_frag.rerank(_top, _fx, OURS_FCFG['FGAP_LAM'])
            _new = [_top[i] for i in _o] + _l[len(_top):]
            _nt += 1; _n1 += _new[0] != _l[0]
            _out.append(';'.join(_new))
        _sub['smiles'] = _out
        _sub.to_csv(_sp, index=False)
        print(f'FGAP lam {{OURS_FCFG["FGAP_LAM"]}} K {{OURS_FCFG["FGAP_K"]}} cov {{OURS_FCFG.get("FGAP_COV")}}: uncovered molecules {{_nunc}} of {{len(_sub)}} | '
              f're-ranked {{_nt}} | top-1 changed {{_n1}} | skipped (time cap) {{_nskip}} | {{time.time()-_ft0:.0f}}s', flush=True)
except Exception as _e:
    if not IS_RERUN:                 # commit run: a bug must fail the commit
        raise
    print('FGAP FAILED -> submission as is', repr(_e), flush=True)
'''
    cells.append(code_cell(hook_f))

if bfrag > 0:    # B. a451 base only, after cell F, BEFORE cell N
    BCFG = dict(BF_LAM=bfrag, BF_K=bfragk, BF_MIN=bfragmin)
    hook_b = f'''# ==== ours (yasunorim; inserted by enveda-casmi26/kernels/e3/build.py -- every base cell is unchanged) ====
# the base's own fragment scorer (frag_rescore, MetFrag-lite) as a third re-scorer where the forward models DID score:
# the base uses it only where neither GLACIER nor ICEBERG scored (whole molecule or a whole same-formula group).
# Here every molecule with a GLACIER or ICEBERG score gets its final top BF_K re-ranked inside same-formula groups by
# z(-log rank) + BF_LAM * z(frag_rescore) (gl_fuse.rerank_multi). Our check: on 171 enveda-np-examples molecules
# (truth among 20 same-formula train isomers) frag_rescore alone ranks the truth at MRR 0.568 (random 0.305).
OURS_BCFG = {BCFG!r}
try:
    _bt0 = time.time()
    _ice_all = ICE_SCORES if isinstance(ICE_SCORES, dict) else {{}}
    def _b_cov(m_):
        _i = _ice_all.get(str(m_), {{}})
        return bool(gl_of(str(m_))) or (isinstance(_i, dict) and any(v is not None for v in _i.values()))
    _bby = {{str(m): g for m, g in te.groupby('molecule_id', sort=False)}}
    _bcache = _fcache if '_fcache' in globals() and isinstance(_fcache, dict) else {{}}
    _sp = '/kaggle/working/submission.csv'
    _sub = pd.read_csv(_sp, dtype=str, keep_default_na=False)
    _out, _nc, _nt, _n1, _nskip = [], 0, 0, 0, 0
    _bdl = _bt0 + 60 * OURS_BCFG['BF_MIN']
    for _m, _s in zip(_sub.molecule_id, _sub.smiles):
        _l = [x for x in str(_s).split(';') if x]
        _g = _bby.get(str(_m))
        if not _b_cov(_m) or len(_l) < 2 or _g is None:
            _out.append(_s); continue
        _nc += 1
        if time.time() > _bdl:
            _nskip += 1; _out.append(_s); continue
        _top = _l[:OURS_BCFG['BF_K']]
        _spec = [dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                      adduct=r.adduct, prec=float(r.precursor_mz), mode=1 if r.ionization_mode == 'positive' else -1)
                 for r in _g.itertuples()][:16]
        _fx = frag_rescore.score_molecule(_spec, _top, cache=_bcache)
        _fd = {{t: float(v) for t, v in zip(_top, _fx) if v is not None}}
        _o = gl_fuse.rerank_multi(_top, list(_top), [-float(np.log(i + 1)) for i in range(len(_top))],
                                  [_form2(t) for t in _top], [_fd], [OURS_BCFG['BF_LAM']], top_n=len(_top))
        _new = [_top[i] for i in _o] + _l[len(_top):]
        _nt += _new != _l; _n1 += _new[0] != _l[0]
        _out.append(';'.join(_new))
    _sub['smiles'] = _out
    _sub.to_csv(_sp, index=False)
    print(f'BFRAG lam {{OURS_BCFG["BF_LAM"]}} K {{OURS_BCFG["BF_K"]}}: covered molecules {{_nc}} of {{len(_sub)}} | order changed {{_nt}} | '
          f'top-1 changed {{_n1}} | skipped (time cap) {{_nskip}} | {{time.time()-_bt0:.0f}}s', flush=True)
except Exception as _e:
    if not IS_RERUN:                 # commit run: a bug must fail the commit
        raise
    print('BFRAG FAILED -> submission as is', repr(_e), flush=True)
'''
    cells.append(code_cell(hook_b))

if pcfix or pcvote or latecut or pcguard or pcdump:   # P. PubChem-only protection (build_pc.py)
    exec(open(os.path.join(HERE, "build_pc.py"), encoding="utf-8").read())
if val > 0:      # V. validation rig (build_val.py): fake test before the smoke switch, stage snapshots, scores at the end
    exec(open(os.path.join(HERE, "build_val.py"), encoding="utf-8").read())

if fins > 0:     # I. a451 base only, appended after the last base cell (after the base's E2R2)
    ICFG = dict(FI_SLOT=fins, FI_K=bfragk, FI_MIN=bfragmin)
    hook_i = f'''# ==== ours (yasunorim; inserted by enveda-casmi26/kernels/e3/build.py -- every base cell is unchanged) ====
# fragment-hedge insert: a third opinion placed at a fixed rank, like the base's engine-2 rank-2 insert. Ranks 1 and 2
# are kept. Among the final top FI_K candidates with rank 1's molecular formula, the one the fragment scorer
# (frag_rescore.score_molecule, with lfrag=1 our learned credits) likes best moves to rank FI_SLOT when it is not already
# above it. Isomer check (truth among 20 same-formula train isomers): learned scorer MRR 0.748 on enveda-180 held out.
OURS_ICFG = {ICFG!r}
try:
    _it0 = time.time()
    _iby = {{str(m): g for m, g in te.groupby('molecule_id', sort=False)}}
    _icache = _fcache if '_fcache' in globals() and isinstance(_fcache, dict) else {{}}
    _sp = '/kaggle/working/submission.csv'
    _sub = pd.read_csv(_sp, dtype=str, keep_default_na=False)
    _out, _nm, _nins, _nskip, _nalr = [], 0, 0, 0, 0
    _idl = _it0 + 60 * OURS_ICFG['FI_MIN']
    _slot = OURS_ICFG['FI_SLOT']
    for _m, _s in zip(_sub.molecule_id, _sub.smiles):
        _l = [x for x in str(_s).split(';') if x]
        _g = _iby.get(str(_m))
        if len(_l) <= _slot or _g is None or _l[0] == 'CCO':
            _out.append(_s); continue
        if time.time() > _idl:
            _nskip += 1; _out.append(_s); continue
        _f1 = _form2(_l[0])
        _top = [t for t in _l[:OURS_ICFG['FI_K']] if _f1 is not None and _form2(t) == _f1]
        if len(_top) < 2:
            _out.append(_s); continue
        _nm += 1
        _spec = [dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                      adduct=r.adduct, prec=float(r.precursor_mz), mode=1 if r.ionization_mode == 'positive' else -1)
                 for r in _g.itertuples()][:16]
        _fx = frag_rescore.score_molecule(_spec, _top, cache=_icache)
        _fd = [(float(v), t) for t, v in zip(_top, _fx) if v is not None and np.isfinite(v)]
        if not _fd:
            _out.append(_s); continue
        _best = max(_fd, key=lambda z: z[0])[1]
        _pos = _l.index(_best)
        if _pos < _slot:
            _nalr += 1; _out.append(_s); continue
        _new = [t for t in _l if t != _best]
        _new.insert(_slot - 1, _best)
        _nins += 1
        _out.append(';'.join(_new[:25]))
    _sub['smiles'] = _out
    _sub.to_csv(_sp, index=False)
    print(f'FINS slot {{_slot}} K {{OURS_ICFG["FI_K"]}}: scored molecules {{_nm}} of {{len(_sub)}} | inserted {{_nins}} | '
          f'already above {{_nalr}} | skipped (time cap) {{_nskip}} | {{time.time()-_it0:.0f}}s', flush=True)
except Exception as _e:
    if not IS_RERUN:                 # commit run: a bug must fail the commit
        raise
    print('FINS FAILED -> submission as is', repr(_e), flush=True)
'''
    cells.append(code_cell(hook_i))

if nl > 0:       # N. after cell F, BEFORE hook C
    NCFG = dict(NL_LAM=nl, NL_K=nlk, NL_COV=nlcov, NL_IONS=bool(nlion))
    hook_n = f'''# ==== ours (yasunorim; inserted by enveda-casmi26/kernels/e3/build.py -- every base cell is unchanged) ====
# neutral-loss substructure evidence (ours_nl): a peak at precursor m/z - L (hexose, glucuronic acid, SO3, H3PO4, CO2,
# NH3, CH3, ...) says the molecule carries the group. The final top NL_K are re-ranked by z(-log rank) + NL_LAM *
# (naive-Bayes log likelihood of the seen / unseen losses given each candidate's groups, raw nats; rates measured on train).
# Molecules with no diagnostic loss, or whose candidates all agree on every group, are unchanged.
OURS_NCFG = {NCFG!r}
_ours_dir = '/kaggle/working/ours_mods'
os.makedirs(_ours_dir, exist_ok=True)
with open(os.path.join(_ours_dir, 'ours_nl.py'), 'w') as _fh:
    _fh.write({open(os.path.join(HERE, "ours_nl.py"), encoding="utf-8").read()!r})
if _ours_dir not in sys.path:
    sys.path.insert(0, _ours_dir)
try:
    _nt0 = time.time()
    if 'te' not in globals():
        print('NL: te missing -> nothing done', flush=True)
    else:
        import ours_nl
        ours_nl.USE_IONS = OURS_NCFG.get('NL_IONS', False)
        _ice_all = ICE_SCORES if 'ICE_SCORES' in globals() and isinstance(ICE_SCORES, dict) else {{}}
        def _n_cov(m_):              # True: the molecule is skipped
            if OURS_NCFG['NL_COV'] != 'blind':
                return False
            _i = _ice_all.get(str(m_), {{}})
            _i = _i if isinstance(_i, dict) and any(v is not None for v in _i.values()) else {{}}
            return ('gl_of' in globals() and bool(gl_of(str(m_)))) or bool(_i)
        _nspec = {{}}
        for _r in te.itertuples():
            _nspec.setdefault(str(_r.molecule_id), []).append(
                (np.column_stack([np.asarray(_r.ms2_mzs, np.float64), np.asarray(_r.ms2_normalized_intensities, np.float64)]),
                 float(_r.precursor_mz)))
        _sp = '/kaggle/working/submission.csv'
        _sub = pd.read_csv(_sp, dtype=str, keep_default_na=False)
        _out, _nseen, _nt, _n1, _nrule = [], 0, 0, 0, {{}}
        for _m, _s in zip(_sub.molecule_id, _sub.smiles):
            _l = [x for x in str(_s).split(';') if x]
            if _n_cov(_m) or len(_l) < 2 or not _nspec.get(str(_m)):
                _out.append(_s); continue
            _seen = ours_nl.observed(_nspec[str(_m)])
            if not any(_seen.values()):
                _out.append(_s); continue
            _nseen += 1
            for _k, _v in _seen.items():
                _nrule[_k] = _nrule.get(_k, 0) + int(_v)
            _top = _l[:OURS_NCFG['NL_K']]
            _o = ours_nl.rerank(_top, ours_nl.score_list(_top, _seen), OURS_NCFG['NL_LAM'])
            _new = [_top[i] for i in _o] + _l[len(_top):]
            _nt += _new != _l; _n1 += _new[0] != _l[0]
            _out.append(';'.join(_new))
        _sub['smiles'] = _out
        _sub.to_csv(_sp, index=False)
        print(f'NL lam {{OURS_NCFG["NL_LAM"]}} K {{OURS_NCFG["NL_K"]}} cov {{OURS_NCFG["NL_COV"]}} ions {{ours_nl.USE_IONS}}: molecules with a diagnostic loss '
              f'{{_nseen}} of {{len(_sub)}} | order changed {{_nt}} | top-1 changed {{_n1}} | rules {{ {{k: v for k, v in _nrule.items() if v}} }} | '
              f'{{time.time()-_nt0:.0f}}s', flush=True)
except Exception as _e:
    if not IS_RERUN:                 # commit run: a bug must fail the commit
        raise
    print('NL FAILED -> submission as is', repr(_e), flush=True)
'''
    cells.append(code_cell(hook_n))

if fp2gap > 0:   # P. after cell N, BEFORE hook C
    PCFG = dict(FP2_LAM=fp2gap, FP2_K=fp2k)
    hook_p = f'''# ==== ours (yasunorim; inserted by enveda-casmi26/kernels/e3/build.py -- every base cell is unchanged) ====
# our fp2 where the forward models are blind: molecules with no GLACIER and no ICEBERG score get their final top FP2_K
# re-ranked by z(-log rank) + FP2_LAM * z(log likelihood of the candidate's Morgan r2 bits under our fp2 nets' bit
# probabilities; ours_fp2.py, nets = the fp2.pt files of the kernel sources). Any error on the rerun: submission as is.
OURS_PCFG = {PCFG!r}
_ours_dir = '/kaggle/working/ours_mods'
os.makedirs(_ours_dir, exist_ok=True)
with open(os.path.join(_ours_dir, 'ours_fp2.py'), 'w') as _fh:
    _fh.write({open(os.path.join(E1, "ours_fp2.py"), encoding="utf-8").read()!r})
if _ours_dir not in sys.path:
    sys.path.insert(0, _ours_dir)
try:
    _pt0 = time.time()
    if 'te' not in globals() or 'ICE_SCORES' not in globals() or 'gl_of' not in globals():
        print('FP2GAP: te / ICE_SCORES / gl_of missing -> nothing done', flush=True)
    else:
        import ours_fp2
        _ice_all = ICE_SCORES if isinstance(ICE_SCORES, dict) else {{}}
        def _p_cov(m_):
            _i = _ice_all.get(str(m_), {{}})
            _i = _i if isinstance(_i, dict) and any(v is not None for v in _i.values()) else {{}}
            return bool(gl_of(str(m_))) or bool(_i)
        _sp = '/kaggle/working/submission.csv'
        _sub = pd.read_csv(_sp, dtype=str, keep_default_na=False)
        _lists = {{}}
        for _m, _s in zip(_sub.molecule_id, _sub.smiles):
            _l = [x for x in str(_s).split(';') if x]
            if not _p_cov(_m) and len(_l) >= 2:
                _lists[str(_m)] = _l[:OURS_PCFG['FP2_K']]
        _te2 = te.copy(); _te2['molecule_id'] = _te2['molecule_id'].astype(str)
        _te2 = _te2[_te2.molecule_id.isin(_lists)]
        _ll = ours_fp2.score(_te2, _lists, log=print) if _lists else {{}}
        _out, _nt, _n1 = [], 0, 0
        for _m, _s in zip(_sub.molecule_id, _sub.smiles):
            _d = _ll.get(str(_m))
            if not _d:
                _out.append(_s); continue
            _l = [x for x in str(_s).split(';') if x]
            _top = _lists[str(_m)]
            _v = np.array([_d.get(x) if _d.get(x) is not None else np.nan for x in _top], np.float64)
            if np.all(np.isnan(_v)):
                _out.append(_s); continue
            _v = np.where(np.isnan(_v), np.nanmin(_v), _v)
            _r = -np.log(np.arange(1, len(_top) + 1, dtype=np.float64))
            _z = lambda x: (x - x.mean()) / x.std() if x.std() > 0 else np.zeros_like(x)
            _o = list(np.argsort(-(_z(_r) + OURS_PCFG['FP2_LAM'] * _z(_v)), kind='stable'))
            _new = [_top[i] for i in _o] + _l[len(_top):]
            _nt += 1; _n1 += _new[0] != _l[0]
            _out.append(';'.join(_new))
        _sub['smiles'] = _out
        _sub.to_csv(_sp, index=False)
        print(f'FP2GAP lam {{OURS_PCFG["FP2_LAM"]}} K {{OURS_PCFG["FP2_K"]}}: blind molecules {{len(_lists)}} of {{len(_sub)}} | '
              f're-ranked {{_nt}} | top-1 changed {{_n1}} | {{time.time()-_pt0:.0f}}s', flush=True)
except Exception as _e:
    if not IS_RERUN:                 # commit run: a bug must fail the commit
        raise
    print('FP2GAP FAILED -> submission as is', repr(_e), flush=True)
'''
    cells.append(code_cell(hook_p))

if iceb > 0:     # the base's ICEBERG budget on the rerun (on the CPU 5400 s scores only part of the molecules)
    _ib = next(i for i, c in enumerate(cells) if c["cell_type"] == "code"
                                            and "TOPN, ICE_LAM, ICE_BUDGET, ICE_PC = 60, 1.0, 5400, True" in src(i))
    cells[_ib]["source"] = src(_ib).replace("TOPN, ICE_LAM, ICE_BUDGET, ICE_PC = 60, 1.0, 5400, True",
                                            f"TOPN, ICE_LAM, ICE_BUDGET, ICE_PC = 60, 1.0, {iceb}, True   # ours: ICE budget (base 5400)")

if npl > 0:      # Q. after cells F / N / P, BEFORE hook C
    QCFG = dict(NP_LAM=npl, NP_K=npk, NP_COV=npcov)
    hook_q = f'''# ==== ours (yasunorim; inserted by enveda-casmi26/kernels/e3/build.py -- every base cell is unchanged) ====
# natural-product-likeness prior (ours_np): the final top NP_K of each molecule are re-ranked by
# z(-log rank) + NP_LAM * z(Ertl NP-likeness score; Ertl et al. 2008, model read from the installed RDKit Contrib/NP_Score).
# The hidden test is Enveda's natural products; the candidate windows mix them with synthetic isomers.
OURS_QCFG = {QCFG!r}
_ours_dir = '/kaggle/working/ours_mods'
os.makedirs(_ours_dir, exist_ok=True)
with open(os.path.join(_ours_dir, 'ours_np.py'), 'w') as _fh:
    _fh.write({open(os.path.join(HERE, "ours_np.py"), encoding="utf-8").read()!r})
if _ours_dir not in sys.path:
    sys.path.insert(0, _ours_dir)
try:
    _qt0 = time.time()
    import ours_np
    ours_np.load(log=print)
    _ice_all = ICE_SCORES if 'ICE_SCORES' in globals() and isinstance(ICE_SCORES, dict) else {{}}
    def _q_cov(m_):                  # True: the molecule is skipped
        if OURS_QCFG['NP_COV'] != 'blind':
            return False
        _i = _ice_all.get(str(m_), {{}})
        _i = _i if isinstance(_i, dict) and any(v is not None for v in _i.values()) else {{}}
        return ('gl_of' in globals() and bool(gl_of(str(m_)))) or bool(_i)
    _sp = '/kaggle/working/submission.csv'
    _sub = pd.read_csv(_sp, dtype=str, keep_default_na=False)
    _out, _nt, _nc, _n1 = [], 0, 0, 0
    for _m, _s in zip(_sub.molecule_id, _sub.smiles):
        _l = [x for x in str(_s).split(';') if x]
        if _q_cov(_m) or len(_l) < 2:
            _out.append(_s); continue
        _top = _l[:OURS_QCFG['NP_K']]
        _o = ours_np.rerank(_top, OURS_QCFG['NP_LAM'])
        _new = [_top[i] for i in _o] + _l[len(_top):]
        _nt += 1; _nc += _new != _l; _n1 += _new[0] != _l[0]
        _out.append(';'.join(_new))
    _sub['smiles'] = _out
    _sub.to_csv(_sp, index=False)
    print(f'NP lam {{OURS_QCFG["NP_LAM"]}} K {{OURS_QCFG["NP_K"]}} cov {{OURS_QCFG["NP_COV"]}}: re-ranked {{_nt}} of {{len(_sub)}} | '
          f'order changed {{_nc}} | top-1 changed {{_n1}} | {{time.time()-_qt0:.0f}}s', flush=True)
except Exception as _e:
    if not IS_RERUN:                 # commit run: a bug must fail the commit
        raise
    print('NP FAILED -> submission as is', repr(_e), flush=True)
'''
    cells.append(code_cell(hook_q))

if txl > 0:      # T. after cell Q (the NP prior), BEFORE hook C: anchors are the final rank-1 structures
    TCFG = dict(TX_LAM=txl, TX_K=txk, TX_COV=txcov)
    hook_t = f'''# ==== ours (yasunorim; inserted by enveda-casmi26/kernels/e3/build.py -- every base cell is unchanged) ====
# test-set chemotype prior (ours_tx): natural products come in families. Each molecule's final top TX_K are re-ranked
# by z(-log rank) + TX_LAM * z(mean top-3 Morgan r2 Tanimoto to the OTHER test molecules' rank-1 structures).
# The anchors are the rank-1 structures before this cell (one pass, no iteration).
# TX_COV 'blind': only the molecules neither GLACIER nor ICEBERG scored are re-ranked, and only the scored molecules
# (whose rank-1 the forward models back) serve as anchors.
OURS_TCFG = {TCFG!r}
_ours_dir = '/kaggle/working/ours_mods'
os.makedirs(_ours_dir, exist_ok=True)
with open(os.path.join(_ours_dir, 'ours_tx.py'), 'w') as _fh:
    _fh.write({open(os.path.join(HERE, "ours_tx.py"), encoding="utf-8").read()!r})
if _ours_dir not in sys.path:
    sys.path.insert(0, _ours_dir)
try:
    _tt0 = time.time()
    import ours_tx
    _sp = '/kaggle/working/submission.csv'
    _sub = pd.read_csv(_sp, dtype=str, keep_default_na=False)
    _lists = {{str(_m): [x for x in str(_s).split(';') if x] for _m, _s in zip(_sub.molecule_id, _sub.smiles)}}
    _ice_all = ICE_SCORES if 'ICE_SCORES' in globals() and isinstance(ICE_SCORES, dict) else {{}}
    def _t_blind(m_):
        _i = _ice_all.get(str(m_), {{}})
        _i = _i if isinstance(_i, dict) and any(v is not None for v in _i.values()) else {{}}
        return not (('gl_of' in globals() and bool(gl_of(str(m_)))) or bool(_i))
    _bl = {{k for k in _lists if _t_blind(k)}} if OURS_TCFG['TX_COV'] == 'blind' else set()
    _anc = ours_tx.anchors({{k: v for k, v in _lists.items() if k not in _bl}})
    _out, _nt, _nc, _n1 = [], 0, 0, 0
    for _m, _s in zip(_sub.molecule_id, _sub.smiles):
        _l = _lists[str(_m)]
        if len(_l) < 2 or (OURS_TCFG['TX_COV'] == 'blind' and str(_m) not in _bl):
            _out.append(_s); continue
        _top = _l[:OURS_TCFG['TX_K']]
        _o = ours_tx.rerank(ours_tx.score_list(str(_m), _top, _anc), OURS_TCFG['TX_LAM'])
        _new = [_top[i] for i in _o] + _l[len(_top):]
        _nt += 1; _nc += _new != _l; _n1 += _new[0] != _l[0]
        _out.append(';'.join(_new))
    _sub['smiles'] = _out
    _sub.to_csv(_sp, index=False)
    print(f'TX lam {{OURS_TCFG["TX_LAM"]}} K {{OURS_TCFG["TX_K"]}} cov {{OURS_TCFG["TX_COV"]}} (blind {{len(_bl)}}): anchors {{len(_anc)}} | re-ranked {{_nt}} of {{len(_sub)}} | '
          f'order changed {{_nc}} | top-1 changed {{_n1}} | {{time.time()-_tt0:.0f}}s', flush=True)
except Exception as _e:
    if not IS_RERUN:                 # commit run: a bug must fail the commit
        raise
    print('TX FAILED -> submission as is', repr(_e), flush=True)
'''
    cells.append(code_cell(hook_t))

if denovo > 0:
    # ---- embedded modules: ours_fp2 / ours_denovo (e1fuse, ours) + pc_join (0.420 notebook, Apache-2.0)
    nb420 = json.load(open(os.path.join(E1, "base_0420.ipynb"), encoding="utf-8"))
    ns = {}
    exec("".join(nb420["cells"][2]["source"]), ns)
    embed = {"pc_join.py": ns["EMBED"]["pc_join.py"],
             "ours_fp2.py": open(os.path.join(E1, "ours_fp2.py"), encoding="utf-8").read(),
             "ours_denovo.py": open(os.path.join(E1, "ours_denovo.py"), encoding="utf-8").read()}
    if pcl > 0:
        embed["ours_pcl.py"] = open(os.path.join(E1, "ours_pcl.py"), encoding="utf-8").read()
    cfg = dict(DENOVO_N=denovo, DENOVO_S=dns, DENOVO_MIN=dnmin, DENOVO_FORMS=dnforms, DENOVO_MAX_LIB=dnlib or None,
               DENOVO_SLOTS=dnslot, DENOVO_SLOT_LIB=dnslotlib,
               DENOVO_SRC=dnsrc, PCL=pcl, PCL_CAP=pclcap, DENOVO_NOINJ=dnnoinj, VERSION=f"ours-{name}")
    hook_a = f'''# ==== ours (yasunorim; inserted by enveda-casmi26/kernels/e3/build.py -- every base cell is unchanged) ====
# de novo (dn1) rows for class 3: engine pass 1 -> dn1 decodes SMILES under the top formulas -> dedupe -> fp2 order ->
# top DENOVO_N injected through pc_join -> engine pass 2 (ranker, features) as for any pool-like candidate.
# Any error / empty decode / the time cap returns the pass-1 (= base) result for that molecule.
OURS_CFG = {cfg!r}
OURS_EMBED = {embed!r}
_ours_dir = '/kaggle/working/ours_mods'
os.makedirs(_ours_dir, exist_ok=True)
for _n, _s in OURS_EMBED.items():
    with open(os.path.join(_ours_dir, _n), 'w') as _fh:
        _fh.write(_s)
if _ours_dir not in sys.path:
    sys.path.insert(0, _ours_dir)
DENOVO_ON = False
try:
    import ours_denovo
    ours_denovo.MAX_NEW = OURS_CFG['DENOVO_N']; ours_denovo.SAMPLES = OURS_CFG['DENOVO_S']
    ours_denovo.MAX_SECS = 60 * OURS_CFG['DENOVO_MIN']; ours_denovo.MAX_FORMS = OURS_CFG['DENOVO_FORMS']
    ours_denovo.MAX_LIB = OURS_CFG['DENOVO_MAX_LIB']
    ours_denovo.NO_INJECT = bool(OURS_CFG.get('DENOVO_NOINJ'))
    if OURS_CFG.get('PCL'):          # ours_pcl: PubChemLite structures instead of dn1 samples (fp2 nets only)
        import ours_pcl
        ours_pcl.install(ours_denovo, log=print)
    ours_denovo.load(log=print)
    ours_denovo.install(E, V, lambda C_, X_, F_, n_: rank_score(np.concatenate([X_, F_], 1), list(FEATURES) + list(n_)),
                        log=print)
    # the base-list loop's molecule id (global `mid` of the next cell) -> per-molecule seed and bookkeeping
    V.run = (lambda _f: (lambda *a, **k: (ours_denovo.CUR.__setitem__('mid', globals().get('mid')), _f(*a, **k))[1]))(V.run)
    DENOVO_ON = True
except Exception as _e:
    if not IS_RERUN:                 # commit run: a bug must fail the commit
        raise
    print('DENOVO FAILED -> base only', repr(_e), flush=True)
print('ours de novo', 'ON' if DENOVO_ON else 'OFF', OURS_CFG, f'{{time.time()-T0:.0f}}s', flush=True)
'''
    hook_b = '''# ==== ours (yasunorim; inserted by enveda-casmi26/kernels/e3/build.py): de novo summary, then release dn1 / fp2 ====
if DENOVO_ON:
    try:
        ours_denovo.summary(print)
        _dn_k = {m: set(v) for m, v in ours_denovo.ADDED.items() if v}
        _dn_t25 = sum(any(k in _dn_k.get(m, ()) for k in BASE[m][1][:25]) for m in BASE)
        _dn_t1 = sum(bool(BASE[m][1]) and BASE[m][1][0] in _dn_k.get(m, ()) for m in BASE)
        print(f'DENOVO in base lists: molecules with rows {len(_dn_k)} | a de novo row in the base top 25 {_dn_t25} '
              f'| at rank 1 {_dn_t1}', f'{time.time()-T0:.0f}s', flush=True)
        json.dump(dict(cfg=OURS_CFG, stats={k: v for k, v in ours_denovo.STATS.items()}, top25=_dn_t25, top1=_dn_t1),
                  open('/kaggle/working/ours_denovo_stats.json', 'w'), default=str)
    except Exception as _e:
        print('DENOVO summary failed', repr(_e), flush=True)
    import gc as _gc
    ours_denovo._M.clear(); ours_denovo.CUR.clear()      # dn1 + fp2 nets off the GPU before ICEBERG / GLACIER
    _gc.collect(); torch.cuda.empty_cache()
'''
    i_eng = find_cell("'''v1 engine exactly as in v3.6")
    i_base = find_cell("'''all molecules -> base lists")
    assert i_eng < i_base
    if pclcap:      # D. rank 1 of submission.csv only for candidates engine 1 had before the injection (ours, 10-20)
        hook_d = """# ==== ours (yasunorim; inserted by enveda-casmi26/kernels/e3/build.py): injected rows may not hold rank 1 ====
# e3v15pcl-1 (PubChemLite into engine 1, both engines vote) lost 0.022 on the LB: wrong injected structures took rank 1.
# Here an injected row at rank 1 swaps with the best row engine 1 already had (pass 1); the injected row keeps rank 2.
if DENOVO_ON and OURS_CFG.get('PCL_CAP'):
    try:
        from rdkit import Chem as _OC
        def _oik(x):
            m_ = _OC.MolFromSmiles(x)
            return _OC.MolToInchiKey(m_)[:14] if m_ is not None else x
        _sp = '/kaggle/working/submission.csv'
        _sub = pd.read_csv(_sp)
        _as = {str(k): v for k, v in ours_denovo.ADDED_SMI.items()}
        _out, _nc = [], 0
        for _m, _s in zip(_sub.molecule_id, _sub.smiles.fillna('')):
            _lm, _dn = _as.get(str(_m), (1.0, []))
            _l = [x for x in str(_s).split(';') if x]
            if _dn and _l:
                _dk = {_oik(x) for x in _dn}
                if _oik(_l[0]) in _dk:
                    _j = next((j for j, x in enumerate(_l) if _oik(x) not in _dk), None)
                    if _j is not None:
                        _l.insert(0, _l.pop(_j)); _nc += 1
            _out.append(';'.join(_l[:25]))
        _sub['smiles'] = _out
        _sub.to_csv(_sp, index=False)
        print('PCL CAP: injected rank-1 rows moved down in', _nc, 'molecules of', len(_sub), flush=True)
    except Exception as _e:
        if not IS_RERUN:
            raise
        print('PCL CAP FAILED -> submission as is', repr(_e), flush=True)
"""
        cells.append(code_cell(hook_d))
    if dnslot:      # C. after the last base cell: the top de novo rows into fixed final slots of submission.csv
        hook_c = """# ==== ours (yasunorim; inserted by enveda-casmi26/kernels/e3/build.py): de novo rows into fixed final slots ====
# library-weak molecules (engine lib_max < DENOVO_SLOT_LIB): the top de novo rows (our fp2 order) are moved to the final
# slots DENOVO_SLOTS of submission.csv, the way the public line slots PubChem-only proposals, instead of the ranker's place.
if DENOVO_ON and OURS_CFG.get('DENOVO_SLOTS'):
    try:
        from rdkit import Chem as _OC
        def _oik(x):
            m_ = _OC.MolFromSmiles(x)
            return _OC.MolToInchiKey(m_)[:14] if m_ is not None else x
        _sp = '/kaggle/working/submission.csv'
        _sub = pd.read_csv(_sp)
        _as = {str(k): v for k, v in ours_denovo.ADDED_SMI.items()}
        _out, _ns = [], 0
        for _m, _s in zip(_sub.molecule_id, _sub.smiles.fillna('')):
            _lm, _dn = _as.get(str(_m), (1.0, []))
            if _dn and _lm < OURS_CFG['DENOVO_SLOT_LIB']:
                _dk = {_oik(x) for x in _dn[:len(OURS_CFG['DENOVO_SLOTS'])]}
                _l = [x for x in str(_s).split(';') if x and _oik(x) not in _dk]
                for _slot, _d in zip(OURS_CFG['DENOVO_SLOTS'], _dn):
                    _l.insert(min(_slot - 1, len(_l)), _d)
                _s = ';'.join(_l[:25]); _ns += 1
            _out.append(_s)
        _sub['smiles'] = _out
        _sub.to_csv(_sp, index=False)
        print('DENOVO slots', OURS_CFG['DENOVO_SLOTS'], 'lib <', OURS_CFG['DENOVO_SLOT_LIB'], 'molecules', _ns, flush=True)
    except Exception as _e:
        if not IS_RERUN:
            raise
        print('DENOVO SLOTS FAILED -> submission as is', repr(_e), flush=True)
"""
        cells.append(code_cell(hook_c))
    cells.insert(i_base + 1, code_cell(hook_b))     # later index first
    cells.insert(i_eng + 1, code_cell(hook_a))

if bx:           # X. port (not ours): ahmedberatozer casmi26-v19-bioext cell 12 block, verbatim, before the training structures
    _ic = find_cell("\'\'\'Our engine (two-ranker + BIO + AFIX) in a subprocess")
    _anc = 'tr = pd.DataFrame({"ik": L["ik"], "smi": L["smi"]}).dropna().drop_duplicates("ik")\\n'
    _c = src(_ic)
    assert _c.count(_anc) == 1, "bx anchor"
    cells[_ic]["source"] = _c.replace(_anc, open(os.path.join(HERE, "bx_block.txt"), encoding="utf-8").read() + _anc)

if ownco or ownpc:   # O. engine 2's candidate pool also takes our own COCONUT structures it does not have (ours, 10-21)
    _ic = find_cell("\'\'\'Our engine (two-ranker + BIO + AFIX) in a subprocess")
    _old = 'tr = pd.DataFrame({"ik": L["ik"], "smi": L["smi"]}).dropna().drop_duplicates("ik")\\n'
    _c = src(_ic)
    assert _c.count(_old) == 1, "ownco anchor"
    _new = (_old
            + '    try:  # ours (yasunorim, 10-21): own COCONUT table, structures not yet in the pool, fingerprinted like the training structures\\n'
            + '        _od = [p for p in glob.glob("/kaggle/input/**/coco_meta.pkl", recursive=True) if "own-coconut" in p]\\n'
            + '        if _od:\\n'
            + '            _om = pickle.load(open(_od[0], "rb"))\\n'
            + '            _ot = pd.DataFrame({"ik": np.asarray(_om["keys"], dtype=object), "smi": np.asarray(_om["smiles"], dtype=object)}).dropna()\\n'
            + '            _ot = _ot[~_ot.ik.isin(set(co_keys)) & ~_ot.ik.isin(set(tr.ik))].drop_duplicates("ik")\\n'
            + '            tr = pd.concat([tr, _ot], ignore_index=True)\\n'
            + '            log(f"+ ours: own COCONUT {len(_ot):,} new structures")\\n'
            + '        else:\\n'
            + '            log("own COCONUT not mounted")\\n'
            + '    except Exception as _oe:\\n'
            + '        log(f"own COCONUT skipped: {_oe!r}")\\n')
    if not ownco:
        _new = _old
    if ownpc:
        _new += ('    try:  # ours (yasunorim, 10-21): own PubChem tier, literature-linked structures not yet in the pool\\n'
                 + '        _pp = [p for p in glob.glob("/kaggle/input/**/pubchem_tier.parquet", recursive=True) if "own-pubchem-tier" in p]\\n'
                 + '        if _pp:\\n'
                 + '            _pt = pd.read_parquet(_pp[0], columns=["inchikey14", "smiles", "n_pmid"])\\n'
                 + f'            _pt = _pt[_pt.n_pmid >= {ownpc}].rename(columns={{"inchikey14": "ik", "smiles": "smi"}})[["ik", "smi"]].dropna()\\n'
                 + '            _pt = _pt[~_pt.ik.isin(set(co_keys)) & ~_pt.ik.isin(set(tr.ik))].drop_duplicates("ik")\\n'
                 + '            tr = pd.concat([tr, _pt], ignore_index=True)\\n'
                 + '            log(f"+ ours: own PubChem tier {len(_pt):,} new structures")\\n'
                 + '        else:\\n'
                 + '            log("own PubChem tier not mounted")\\n'
                 + '    except Exception as _pe2:\\n'
                 + '        log(f"own PubChem tier skipped: {_pe2!r}")\\n')
    cells[_ic]["source"] = _c.replace(_old, _new)

if n1neg:   # G. ours: N1A's [M+H]+ proxies extended to negative-mode-only molecules (charge-flipped peaks)
    _ic = find_cell("# ---- N1A_MCE") if False else next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and "N1_CORE_SRC = ''.join([" in src(i))
    _c = src(_ic)
    _o1 = "    print('[N1]', N1K.selftest(), flush=True)\n"
    _o2 = "WLp=0, proxy_empty=0)"
    assert _c.count(_o1) == 1 and _c.count(_o2) == 1, ("n1neg anchors", _c.count(_o1), _c.count(_o2))
    _patch = (_o1 + """    # ==== ours (yasunorim, 10-22): n1neg -- a GLACIER-blind molecule with no positive proxy also gets [M+H]+ proxies
    # from its [M-H]- / [M+CH2O2-H]- spectra: M from the negative precursor, the precursor region cut like N1A's, every
    # fragment m/z + 2 x proton ([F-H]- -> [F+H]+), relabelled [M+H]+ positive. The bench core stays byte-identical; its
    # build_variants / mol_flags / arm_tags are wrapped here.
    _ng_bv0, _ng_mf0, _ng_at0 = N1K.build_variants, N1K.mol_flags, N1K.arm_tags
    def _ng_proxy(sp):
        try:
            prec = float(sp['prec'])
        except Exception:
            return None
        ad = sp.get('adduct')
        if ad == '[M-H]-':
            M = prec + N1K.PROTON; cut = prec - N1K.CUT_DA
        elif ad == '[M+CH2O2-H]-':
            M = prec - 44.997655; cut = M - N1K.PROTON - N1K.CUT_DA
        else:
            return None
        k = N1K._keep_below(sp, cut, N1K.MIN_PEAKS)
        if k is None:
            return None
        out = dict(sp)
        out.update(mz=[float(x) + 2 * N1K.PROTON for x in k[0]], it=[float(x) for x in k[1]], prec=M + N1K.PROTON,
                   adduct='[M+H]+', mode='positive', n1_src=ad)
        return out
    def _ng_bv(items_all):
        out, st = _ng_bv0(items_all)
        by = {str(it['mid']): it for it in items_all}
        for o in out:
            if str(o['mid']).startswith(('n1x:', 'n1b:')):   # the base's synthetic commit exercise stays as it is
                continue
            for j, sp in enumerate(by[str(o['mid'])].get('spectra') or []):
                if isinstance(sp, dict) and sp.get('mode') == 'negative':
                    p = _ng_proxy(sp)
                    if p is not None:
                        o['spectra'].append(dict(p, sid=f'{j}:NEGp', tag='NEGp')); st['NEGp'] = st.get('NEGp', 0) + 1
        return out, st
    def _ng_mf(item):
        fl = _ng_mf0(item)
        fl['has_NEGp'] = any(s.get('tag') == 'NEGp' for s in item['spectra'])
        return fl
    def _ng_at(arm, flags):
        tags, mode = _ng_at0(arm, flags)
        if arm in ('N1A', 'N1A_D') and not flags.get('has_H') and not flags.get('has_NH4p') and not flags.get('has_WLp'):
            tags = tuple(tags) + ('NEGp',)
        return tags, mode
    N1K.build_variants, N1K.mol_flags, N1K.arm_tags = _ng_bv, _ng_mf, _ng_at
    print('[N1] ours n1neg: negative-only blind molecules get charge-flipped [M+H]+ proxies', flush=True)
""")
    _c = _c.replace(_o1, _patch).replace(_o2, "WLp=0, NEGp=0, proxy_empty=0)")
    cells[_ic]["source"] = _c

if ownpcnp > 0:   # Pn. own PubChem tier, natural-product-like part only, into engine 2's pool (ours, 10-22)
    _ic = find_cell("\'\'\'Our engine (two-ranker + BIO + AFIX) in a subprocess")
    _old = '    tr = tr[~tr.ik.isin(set(co_keys))]\\n'
    _c = src(_ic)
    assert _c.count(_old) == 1, "ownpcnp anchor"
    _new = ('    try:  # ours (yasunorim, 10-22): own PubChem tier (>= 1 PubMed link), only structures with Ertl NP-likeness >= th\\n'
            + '        _pp = [p for p in glob.glob("/kaggle/input/**/pubchem_tier.parquet", recursive=True) if "own-pubchem-tier" in p]\\n'
            + '        sys.path.insert(0, "/kaggle/working/ours_bt")\\n'
            + '        import ours_np\\n'
            + '        ours_np.load(log=log)\\n'
            + '        _pt = pd.read_parquet(_pp[0], columns=["inchikey14", "smiles", "n_pmid"])\\n'
            + '        _pt = _pt[_pt.n_pmid >= 1].rename(columns={"inchikey14": "ik", "smiles": "smi"})[["ik", "smi"]].dropna()\\n'
            + '        _pt = _pt[~_pt.ik.isin(set(co_keys)) & ~_pt.ik.isin(set(tr.ik))].drop_duplicates("ik")\\n'
            + '        with MPool(workers) as _mp:\\n'
            + '            _ns = np.array([np.nan if v is None else v for v in _mp.map(ours_np.score_smiles, list(_pt.smi), chunksize=5000)], float)\\n'
            + f'        _pt = _pt[_ns >= {ownpcnp}]\\n'
            + '        tr = pd.concat([tr, _pt], ignore_index=True)\\n'
            + f'        log(f"+ ours: own PubChem tier, NP-likeness >= {ownpcnp}: {{len(_pt):,}} new structures")\\n'
            + '    except Exception as _npe:\\n'
            + '        log(f"own PubChem NP part skipped: {_npe!r}")\\n')
    cells[_ic]["source"] = _c.replace(_old, _new + _old)

if bt or ownpcnp > 0:   # W. our modules for engine 2's subprocess
    _ic = find_cell("\'\'\'Our engine (two-ranker + BIO + AFIX) in a subprocess")
    _w = ("# ==== ours (yasunorim; inserted by enveda-casmi26/kernels/e3/build.py) ====\n"
          "# ours_bt.py / ours_np.py for engine 2's subprocess\n"
          "import os\nos.makedirs('/kaggle/working/ours_bt', exist_ok=True)\n"
          f"open('/kaggle/working/ours_bt/ours_bt.py', 'w').write({open(os.path.join(HERE, 'ours_bt.py'), encoding='utf-8').read()!r})\n"
          f"open('/kaggle/working/ours_bt/ours_np.py', 'w').write({open(os.path.join(HERE, 'ours_np.py'), encoding='utf-8').read()!r})\n"
          "print('ours_bt / ours_np written')\n")
    cells.insert(_ic, code_cell(_w))

if bt:   # B. ours_bt: biotransformation neighbours at the test masses into engine 2's pool (ours, 10-22)
    _ic = find_cell("\'\'\'Our engine (two-ranker + BIO + AFIX) in a subprocess")
    _old = '    tr = tr[~tr.ik.isin(set(co_keys))]\\n'
    _c = src(_ic)
    assert _c.count(_old) == 1, "bt anchor"
    _new = ('    try:  # ours (yasunorim, 10-22): ours_bt, one-step biotransformation neighbours that land on a test mass\\n'
            + '        sys.path.insert(0, "/kaggle/working/ours_bt")\\n'
            + '        import ours_bt\\n'
            + '        _tp = next((a for a in sys.argv if str(a).endswith("test.parquet")), None)\\n'
            + '        _bt = ours_bt.extend(tr, co_keys, co_smi, co_mass, _tp, pv.neutral_mass, canon_key, log, workers)\\n'
            + '        tr = pd.concat([tr, _bt], ignore_index=True)\\n'
            + '    except Exception as _bte:\\n'
            + '        log(f"ours_bt skipped: {_bte!r}")\\n')
    cells[_ic]["source"] = _c.replace(_old, _new + _old)

if mmp > 0:      # M. after the engine cell, BEFORE hook A (ours_mmp must wrap E.generate before pc_join does)
    MCFG = dict(MMP_N=mmp, MMP_MINC=mmpc, MMP_TWO=mmp2)
    hook_m = f'''# ==== ours (yasunorim; inserted by enveda-casmi26/kernels/e3/build.py -- every base cell is unchanged) ====
# MMP class-3 generator (ours_mmp): replacement rules mined from all train structures (one acyclic single bond, same
# larger side) applied to the spectral analogs; products that land on the target mass join the v1 engine's candidates
# and are scored by its ranker like the base generator's products. Any error: the base generator only.
OURS_MCFG = {MCFG!r}
_ours_dir = '/kaggle/working/ours_mods'
os.makedirs(_ours_dir, exist_ok=True)
with open(os.path.join(_ours_dir, 'ours_mmp.py'), 'w') as _fh:
    _fh.write({open(os.path.join(E1, "ours_mmp.py"), encoding="utf-8").read()!r})
if _ours_dir not in sys.path:
    sys.path.insert(0, _ours_dir)
MMP_ON = False
try:
    import ours_mmp
    ours_mmp.mine(os.path.join(COMP, 'train.parquet'), workers=4, min_count=OURS_MCFG['MMP_MINC'], log=print)
    ours_mmp.install(E, max_new=OURS_MCFG['MMP_N'], two_step=OURS_MCFG['MMP_TWO'])
    MMP_ON = True
except Exception as _e:
    if not IS_RERUN:                 # commit run: a bug must fail the commit
        raise
    print('MMP FAILED -> base generator only', repr(_e), flush=True)
print('ours MMP', 'ON' if MMP_ON else 'OFF', OURS_MCFG, f'{{time.time()-T0:.0f}}s', flush=True)
'''
    _ie = find_cell("'''v1 engine exactly as in v3.6")
    cells.insert(_ie + 1, code_cell(hook_m))
    _ib = find_cell("'''all molecules -> base lists")
    cells.insert(_ib + 1, code_cell("# ==== ours (yasunorim): MMP summary ====\nif MMP_ON:\n    print('MMP stats', ours_mmp.STATS, flush=True)\n"))

if fpe or ebe:   # F. ours (10-26): fold-safe FPNet ensemble (dmitriigluzdov/casmi26-fold-safe-fpnet holds 5 models, each
    # trained without one identity-disjoint fold and without the NP panel; the base uses only fold0)
    assert base == "f465", "fpe / ebe are written for the f465 frozen pipeline"
    if fpe:
        _hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "bank = fpnet.ModelBank(models + [fold0], device=dev)" in src(i)]
        assert len(_hits) == 1, _hits
        _c = src(_hits[0])
        _old = "    bank = fpnet.ModelBank(models + [fold0], device=dev)\\n"
        assert _c.count(_old) == 1, "fpe anchor"
        _new = (_old
                + "    try:  # ours (yasunorim, 10-26): fold0 alone -> mean of the 5 fold-safe FPNets (A, B keep 1/3 each)\\n"
                + "        _of = sorted(glob.glob(os.path.join(os.path.dirname(fold0), \"fpnet_fold[0-4].pt\")))\\n"
                + "        assert len(_of) == 5, _of\\n"
                + "        _fm = [fpnet.load_model(p, dev) for p in _of]\\n"
                + "        assert all(m.nbits == bank.nbits for m in _fm)\\n"
                + "        bank.models = [bank.models[0]] * 5 + [bank.models[1]] * 5 + _fm\\n"
                + "        print(\"ours fpe: PubChem FPNet = A, B + mean of 5 fold-safe models\", flush=True)\\n"
                + "    except Exception as _fe:\\n"
                + "        print(\"ours fpe skipped:\", repr(_fe), flush=True)\\n")
        cells[_hits[0]]["source"] = _c.replace(_old, _new)
    if ebe:
        _ic = find_cell("'''v1 engine exactly as in v3.6")
        _c = src(_ic)
        _old = "bank = fpnet.ModelBank([_FULL[0] if _FULL else os.path.join(V4MOD, 'fpnet_0.pt')], device=dev)\n"
        assert _c.count(_old) == 1, "ebe anchor"
        _new = (_old
                + "try:  # ours (yasunorim, 10-26): engine FP bank = full1 (1/2) + mean of the 5 fold-safe FPNets (1/2)\n"
                + "    _of = sorted(glob.glob(str(FOLD / 'fpnet_fold[0-4].pt')))\n"
                + "    assert _FULL and len(_of) == 5, _of\n"
                + "    _fm = [fpnet.load_model(p, dev) for p in _of]\n"
                + "    assert all(m.nbits == bank.nbits for m in _fm)\n"
                + "    bank.models = [bank.models[0]] * 5 + _fm\n"
                + "    print('ours ebe: engine FP bank = full1 + mean of 5 fold-safe models', flush=True)\n"
                + "except Exception as _fe:\n"
                + "    print('ours ebe skipped:', repr(_fe), flush=True)\n")
        cells[_ic]["source"] = _c.replace(_old, _new)

if rknew > 0:   # R. ours (10-27): leak-free ranker rows -> new lambdarank booster mixed into the engine-1 ranker
    assert base == "f465", "rknew is written for the f465 frozen pipeline"
    _ie = next(i for i, c in enumerate(cells) if c["cell_type"] == "code"
               and "RK_FEATS = list(RK['features']); RK_B = [lgb.Booster(model_str=s) for s in RK['boosters']]" in "".join(c["source"]))
    _src = "".join(cells[_ie]["source"])
    _old = "RK_FEATS = list(RK['features']); RK_B = [lgb.Booster(model_str=s) for s in RK['boosters']]\n"
    _new = _old + f"""# ==== ours (yasunorim; rknew): a lambdarank booster fitted on our leak-free rows (held-out molecules, fold-safe FP) ====
OURS_RKW = {rknew}
try:
    _rkp = sorted(glob.glob('/kaggle/input/**/rk_rows.parquet', recursive=True), key=len)[0]
    _rd = pd.read_parquet(_rkp).drop_duplicates(['molecule_id', 'key']).sort_values('molecule_id', kind='stable')
    _rd = _rd[_rd.groupby('molecule_id').label.transform('max') > 0]
    _rg = _rd.groupby('molecule_id', sort=True).size().values
    _RKC = [i for i, f in enumerate(RK_FEATS) if not ({rknomv} and f.startswith('model_views'))]
    _ds = lgb.Dataset(_rd[[RK_FEATS[i] for i in _RKC]].values.astype(np.float32), _rd.label.values, group=_rg)
    _bn = lgb.train(dict(objective='lambdarank', learning_rate=0.03, num_leaves=31, min_data_in_leaf=50, bagging_fraction=0.8,
                         bagging_freq=1, feature_fraction=0.7, lambdarank_truncation_level=25, verbose=-1, seed=0, num_threads=4),
                    _ds, num_boost_round=400)
    _RK_B0 = list(RK_B)
    def _rk_mix(Xs, _b0=_RK_B0, _bn=_bn, _w=OURS_RKW, _RKC=_RKC):
        s0 = np.mean([b.predict(Xs, num_threads=4) for b in _b0], axis=0)
        s1 = _bn.predict(np.ascontiguousarray(Xs[:, _RKC]), num_threads=4)
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9) if len(v) > 1 else v * 0
        return (1 - _w) * z(s0) + _w * z(s1) + 0 * s0
    OURS_RK_MIX = _rk_mix
    print('ours rknew: rows', len(_rd), 'molecules', len(_rg), 'weight', OURS_RKW, 'features', len(_RKC), '| from', _rkp, flush=True)
except Exception as _e:
    OURS_RK_MIX = None
    print('ours rknew skipped:', repr(_e), flush=True)
"""
    assert _src.count(_old) == 1
    _src = _src.replace(_old, _new)
    _old2 = "    return np.mean([b.predict(Xs, num_threads=4) for b in RK_B], axis=0)\n"
    assert _src.count(_old2) == 1
    _src = _src.replace(_old2, "    if OURS_RK_MIX is not None:   # ours (rknew)\n        return OURS_RK_MIX(Xs)\n" + _old2)
    cells[_ie]["source"] = _src

if c1r > 0:   # C1R. ours (11-02, Opus audit part 3): a class-1 ranker for the library-bearing candidates of engine 1
    assert base in ("f465", "p477") and rknew == 0, "c1r is written for the frozen_0465 engine (f465 / p477), without rknew"
    _ie = next(i for i, c in enumerate(cells) if c["cell_type"] == "code"
               and "RK_FEATS = list(RK['features']); RK_B = [lgb.Booster(model_str=s) for s in RK['boosters']]" in "".join(c["source"]))
    _src = "".join(cells[_ie]["source"])
    _old = "RK_FEATS = list(RK['features']); RK_B = [lgb.Booster(model_str=s) for s in RK['boosters']]\n"
    _new = _old + f"""# ==== ours (yasunorim; build.py c1r={c1r}): class-1 ranker for the candidates that have library spectra ====
# Hidden class 1 = the molecule's own timsTOF spectra are not public, but other instruments' spectra are. The public ranker was
# fitted on rows where the molecule's own spectrum was in the library, so it under-trusts other-instrument matches (our leak-free
# rows e3rk0: c1 MRR 0.866). Fitted here on the c1 molecules of those rows (lib_hit > 0 candidates only; features = library match,
# analog, mass/formula context, untrained fragment explanation -- no FPNet / fragnet / frag2 / derivation / model_views).
# Per molecule, only the candidates with library spectra swap among their own base slots, by z(base) + w z(c1 ranker); every
# candidate without spectra (the class-2/3 truth) keeps its slot and score. 5-fold CV on e3rk0: c1 0.866 -> 0.908, c2 unchanged.
OURS_C1R_W = {c1r}
OURS_C1R = None
OURS_C1R_ST = dict(calls=0, swapped=0, top1_changed=0, errors=0)
try:
    _C1F = {C1R_FEATS!r}
    _p1 = {{f: i for i, f in enumerate(RK_FEATS)}}
    assert all(f in _p1 for f in _C1F) and 'lib_hit' in _p1, [f for f in _C1F if f not in _p1]
    _rkp = sorted(glob.glob('/kaggle/input/**/casmi26-e3rk0/rk_rows.parquet', recursive=True), key=len)[0]
    _rd = pd.read_parquet(_rkp, columns=sorted(set(['molecule_id', 'key', 'label', 'cls'] + _C1F)))
    _rd = _rd.drop_duplicates(['molecule_id', 'key'])
    _rd = _rd[(_rd.cls == 'c1') & (_rd.lib_hit > 0)]
    try:   # a validation run must not train on its own held-out molecules
        _tid = set(pd.read_parquet(os.path.join(COMP, 'test.parquet'), columns=['molecule_id']).molecule_id.astype(str))
        _rd = _rd[~_rd.molecule_id.astype(str).isin(_tid)]
    except Exception:
        pass
    _rd = _rd[_rd.groupby('molecule_id').label.transform('max') > 0].sort_values('molecule_id', kind='stable')
    assert _rd.molecule_id.nunique() >= 200, _rd.molecule_id.nunique()
    _c1b = lgb.train(dict(objective='lambdarank', learning_rate=0.03, num_leaves=15, min_data_in_leaf=30, bagging_fraction=0.8,
                          bagging_freq=1, feature_fraction=0.7, lambdarank_truncation_level=25, verbose=-1, seed=0, num_threads=4,
                          deterministic=True, force_col_wise=True),
                     lgb.Dataset(_rd[_C1F].values.astype(np.float32), _rd.label.values,
                                 group=_rd.groupby('molecule_id', sort=True).size().values), num_boost_round=300)
    _c1i = [_p1[f] for f in _C1F]; _c1h = _p1['lib_hit']
    def _c1r(Xs, s0, _b=_c1b, _ci=_c1i, _hi=_c1h, _w=OURS_C1R_W, _st=OURS_C1R_ST):
        _st['calls'] += 1
        try:
            s0 = np.asarray(s0, np.float64)
            h = np.where(Xs[:, _hi] > 0)[0]
            if len(h) < 2:
                return s0
            s1 = _b.predict(np.ascontiguousarray(Xs[h][:, _ci], dtype=np.float32), num_threads=4)
            z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
            key = z(s0[h]) + _w * z(s1)
            out = s0.copy()
            out[h[np.argsort(-key, kind='stable')]] = np.sort(s0[h])[::-1]   # same score values, library slots re-dealt
            if not np.array_equal(out, s0):
                _st['swapped'] += 1
            if int(np.argmax(out)) != int(np.argmax(s0)):
                _st['top1_changed'] += 1
            return out
        except Exception as _e1:
            _st['errors'] += 1
            return s0
    OURS_C1R = _c1r
    print('ours c1r: rows', len(_rd), 'molecules', _rd.molecule_id.nunique(), 'weight', OURS_C1R_W, 'features', len(_C1F), '| from', _rkp, flush=True)
except Exception as _e:
    OURS_C1R = None
    print('ours c1r skipped:', repr(_e), flush=True)
"""
    assert _src.count(_old) == 1, "c1r anchor 1"
    _src = _src.replace(_old, _new)
    _old2 = "    return np.mean([b.predict(Xs, num_threads=4) for b in RK_B], axis=0)\n"
    assert _src.count(_old2) == 1, "c1r anchor 2"
    _src = _src.replace(_old2, "    _s0 = np.mean([b.predict(Xs, num_threads=4) for b in RK_B], axis=0)\n"
                               "    return OURS_C1R(Xs, _s0) if OURS_C1R is not None else _s0   # ours (c1r)\n")
    cells[_ie]["source"] = _src
    _il = next(i for i, c in enumerate(cells) if c["cell_type"] == "code"
               and "print('errors', n_err, '| popularity re-ranked lists', n_pp)\n" in "".join(c["source"]))
    _src = "".join(cells[_il]["source"])
    _old3 = "print('errors', n_err, '| popularity re-ranked lists', n_pp)\n"
    assert _src.count(_old3) == 1, "c1r anchor 3"
    cells[_il]["source"] = _src.replace(_old3, _old3 + "print('ours c1r stats', globals().get('OURS_C1R_ST'), flush=True)   # ours (c1r)\n")

# Z. last cell (every build): drop the ICEBERG site tree from /kaggle/working. It holds > 500 files, and the kernel
# output listing is paged at 500, so the workflow's `kaggle kernels output` never reached submission.csv
# (e3mmp100c-2, 10-14). Only scratch directories go; submission.csv and the audit files stay.
cells.append(code_cell("""# ==== ours (yasunorim): drop scratch trees from /kaggle/working (the output listing is paged at 500 files) ====
import os as _os, shutil as _sh
for _d in ('ice_site', 'gl_site', '__pycache__', 'ours_mods'):
    _p = _os.path.join('/kaggle/working', _d)
    if _os.path.isdir(_p):
        _sh.rmtree(_p, ignore_errors=True)
_n = sum(len(f) for _, _, f in _os.walk('/kaggle/working'))
print('files left in /kaggle/working', _n, '| submission.csv', _os.path.isfile('/kaggle/working/submission.csv'), flush=True)
"""))
cells.insert(0, {"cell_type": "markdown", "metadata": {}, "source":
                 f"# casmi26 {name} (yasunorim)\n\n"
                 + ("Base: [CASMI26 E006 Window 40 ICE Fallback True (public LB 0.440)]"
                    "(https://www.kaggle.com/code/canqiang/casmi26-e006-window-40-ice-fallback-true) by canqiang, version 1, "
                    "Apache-2.0, and everything it credits (cells below, unchanged). " if base == "e006" else
                    "Base: [Forensics Lab: Apex Synthesis (public LB 0.451 as titled)]"
                    "(https://www.kaggle.com/code/saddamaditya/0-451-sota-forensics-lab-apex-synthesis) by saddamaditya, "
                    "version 1 (E006 + PubChem promotion rel>150 + engine-2 rank-2 + fragment gap / group gap), Apache-2.0, "
                    "and everything it credits (cells below, unchanged). " if base == "a451" else
                    "Base: [casmi26-v15-n1a](https://www.kaggle.com/code/ahmedberatozer/casmi26-v15-n1a) by Ahmed Berat Ozer, "
                    "version 1 (its v14, public LB 0.455 = E006 lineage + PubChemLite CC0 candidates in engine 2, + N1A GLACIER proxies "
                    "from seyitkaangunes), Apache-2.0 lineage, and everything it credits (cells below, unchanged). " if base == "v15" else
                    "Base: the pipeline of [Candidate-aware PubChem promotion 0.465](https://www.kaggle.com/code/sanpier/candidate-aware-pubchem-promotion-0-465) "
                    "by Saner Turhaner (its embedded frozen_0465.ipynb, version 7) = [CASMI 26: The Data Behind Spectra to Structures]"
                    "(https://www.kaggle.com/code/dmitriigluzdov/casmi-26-the-data-behind-spectra-to-structures) by dmitriigluzdov, v16 "
                    "(public LB 0.464), + sanpier's candidate-specific rank-1 PubChem promotion (public LB 0.465); everything they credit "
                    "(cells below, unchanged). " if base == "f465" else
                    "Base: [casmi26-v22-n1-challenger](https://www.kaggle.com/code/ahmedberatozer/casmi26-v22-n1-challenger) by Ahmed Berat Ozer "
                    "(= his v15-n1a + the N1 challenger of flexonafft, casmi26-closing-the-evidence-gap v47, also dmitriigluzdov v16 "
                    "public LB 0.464: GLACIER proxies kept where ICEBERG scores exist, joint ICEBERG + proxy-GLACIER re-ordering), "
                    "Apache-2.0 lineage, and everything it credits (cells below, unchanged). ")
                 + ("Ported (not ours): the group-gap fragment step of saddamaditya's Apex Synthesis (public 0.451, Apache-2.0): "
                    "the v7c and E005-E007 cells are taken from it (fragment evidence also for same-formula groups no simulator scored). " if gg else "")
                 + ("Ours: the base's fragment scorer (frag_rescore) scores with our learned peak credits (bucket = cleavage "
                    "level x hydrogen shift of the cheapest explanation, linear and sqrt intensity; listwise fit on 4,432 "
                    "train isomer panels; held out MRR 0.723 -> 0.748 on enveda-180, 0.567 -> 0.584 on np-examples). " if lfrag else "")
                 + (f"Ours: the base's fragment scorer (frag_rescore) also re-ranks molecules GLACIER or ICEBERG DID score: "
                    f"final top {bfragk}, inside same-formula groups, z(-log rank) + {bfrag} z(frag_rescore). " if bfrag > 0 else "")
                 + (f"VALIDATION RUN (val={val}, valsrc={valsrc}): the test is replaced by {val} molecules held out of train; no submission. " if val > 0 else "")
                 + (f"Ours (fins={fins}): ranks 1-{fins-1} kept; the fragment scorer's top pick among the final top {bfragk} with rank 1's formula moves to rank {fins}. " if fins > 0 else "")
                 + (f"Ours (pcl={pcl}): PubChemLite CC0 structures (the base gives them to engine 2 only) also enter engine 1: "
                    f"after engine 1's pass 1, PubChemLite structures with its top formulas (+-5 ppm, RDKit formula check), not "
                    f"already candidates, ordered by our fp2 log likelihood, top {pcl} injected through pc_join (huseyinemreaksoy, "
                    f"v4n fusion 0.420) into a second engine-1 pass, so both engines can vote for them. " if pcl > 0 else "")
                 + ("Ours (ownco=1): engine 2's candidate pool also takes the structures of our own COCONUT table "
                    "(yasunorim/casmi26-own-coconut-candidates, built from the official COCONUT dump; 38k structures more than the "
                    "public COCONUT table) that the pool does not have, fingerprinted like the training structures. " if ownco else "")
                 + ("Ours (n1neg=1): N1A's [M+H]+ proxies (seyitkaangunes) extended to GLACIER-blind molecules that have only "
                    "negative [M-H]- / [M+CH2O2-H]- spectra: M from the negative precursor, the precursor region cut like N1A, every "
                    "fragment m/z + 2 x proton ([F-H]- -> [F+H]+), relabelled [M+H]+ (25 of the 400 visible test molecules). " if n1neg else "")
                 + (f"Ours (ownpcnp={ownpcnp}): engine 2's candidate pool also takes the structures of our own PubChem tier with at "
                    f"least one PubMed link and an Ertl NP-likeness score >= {ownpcnp} (RDKit Contrib/NP_Score model) that the pool "
                    "does not have, fingerprinted like the training structures. " if ownpcnp > 0 else "")
                 + ("Ours (bt=1, ours_bt.py): for every test target mass, one-step biotransformation neighbours of the pool and "
                    "training structures (sugar off, + hexose / deoxyhexose / glucuronic acid / pentose on a phenol, -/+ CH2, + SO3, "
                    "+/- O, + H2) that land within 10 ppm of it join engine 2's candidate pool (at most 40 per target, RDKit "
                    "reactions, fingerprinted like the training structures). " if bt else "")
                 + ("Port (not ours): ahmedberatozer casmi26-v19-bioext's BX block (engine 2's pool also takes PubChem structures from "
                    "biological depositors, output of ahmedberatozer/casmi26-bioext-build), verbatim. " if bx else "")
                 + (f"Ours (ownpc={ownpc}): engine 2's candidate pool also takes the structures of our own PubChem tier "
                    f"(yasunorim/casmi26-own-pubchem-tier, built from the PubChem FTP CID-PMID / CID-SMILES / InChIKey files) with at least "
                    f"{ownpc} PubMed links that the pool does not have, fingerprinted like the training structures. " if ownpc else "")
                 + ("Ours (pclcap=1): an injected row at rank 1 of the final list swaps with the best row engine 1 already had "
                    "before the injection (the injected row keeps rank 2). " if pclcap else "")
                 + (f"Ours (dnnoinj=1): the proposed rows are not injected into the engines; only the slot cell uses them (final "
                    f"slots {dnslot} where lib_max < {dnslotlib}). " if dnnoinj else "")
                 + (f"Ours: formula-constrained de novo candidates (our dn1 model, ordered by our fp2) injected into the "
                    f"main engine through pc_join (huseyinemreaksoy, v4n fusion 0.420) in a second engine pass; max "
                    f"{denovo} rows per molecule, {dnmin:.0f} min cap. Two inserted cells are marked 'ours'. "
                    if denovo > 0 and not pcl else "")
                 + (f"Ours: MMP class-3 generator (replacement rules mined from train, applied to the spectral analogs; max "
                    f"{mmp} products per molecule) inside the main engine's generator. " if mmp > 0 else "")
                 + (f"Ours: where neither GLACIER nor ICEBERG scored a molecule, its final top {fgapk} are re-ranked by "
                    f"z(-log rank) + {fgap} z(our 1-2 bond-cut fragment explanation of the spectra)"
                    + (" (fgapcov=ice: every molecule without an ICEBERG score, GLACIER-scored ones included)" if fgapcov == "ice" else "")
                    + (" minus its chance rate (mean over the spectra shifted by +-3/5/9 Da, our decoy correction)" if fgapdec else "")
                    + ". " if fgap > 0 else "")
                 + (f"Ours: neutral-loss substructure evidence (diagnostic losses such as hexose, glucuronic acid, SO3, CO2 "
                    f"from the precursor; rates measured on train) re-ranks the final top {nlk} by z(-log rank) + {nl} "
                    f"x (naive-Bayes log likelihood, nats){' (only where neither GLACIER nor ICEBERG scored)' if nlcov == 'blind' else ''}"
                    f"{'; diagnostic product ions (phosphocholine, benzoyl, caffeoyl, immonium ions, HSO4-, ...) join the evidence' if nlion else ''}. "
                    if nl > 0 else "")
                 + (f"Ours: where neither GLACIER nor ICEBERG scored a molecule, its final top {fp2k} are re-ranked by "
                    f"z(-log rank) + {fp2gap} z(our fp2 Morgan-bit log likelihood). " if fp2gap > 0 else "")
                 + (f"Ours: natural-product-likeness prior: the final top {npk} are re-ranked by z(-log rank) + {npl} "
                    f"z(Ertl NP-likeness, RDKit Contrib/NP_Score model){' (only where neither GLACIER nor ICEBERG scored)' if npcov == 'blind' else ''}. "
                    if npl > 0 else "")
                 + (f"Ours: test-set chemotype prior: the final top {txk} are re-ranked by z(-log rank) + {txl} "
                    f"z(mean top-3 Tanimoto to the other test molecules' rank-1 structures)"
                    f"{' (only where neither GLACIER nor ICEBERG scored; anchors = the scored molecules)' if txcov == 'blind' else ''}. " if txl > 0 else "")
                 + (f"Ours (CPU): the base's ICEBERG budget raised from 5400 s to {iceb} s so the CPU scores more molecules. " if iceb > 0 else "")
                 + ("This build adds nothing (reference run). " if denovo == 0 and mmp == 0 and fgap == 0 and nl == 0 and fp2gap == 0 and npl == 0 and txl == 0 and iceb == 0 and bfrag == 0 and not lfrag and fins == 0 else "")
                 + (f"Ported (not ours): sanpier's neural rerank of the final 25 ([PubChem + Neural025 - LB 0.466](https://www.kaggle.com/code/sanpier/pubchem-neural025-lb-0-466), "
                    f"model dataset sanpier/casmi-spectrum-model-v1), reciprocal-rank weight {nnw}, offset 3, as the last step. " if nnw > 0 else "")
                 + ("Ours (fpe=1): the PubChem channel's fingerprint logits use the mean of the five fold-safe FPNets "
                    "(dmitriigluzdov/casmi26-fold-safe-fpnet, each trained without one identity-disjoint fold) instead of fold0 alone. " if fpe else "")
                 + ("Ours (ebe=1): the engine's FP bank averages fpnet_full1 (1/2) with the mean of the five fold-safe FPNets (1/2). " if ebe else "")
                 + "Built by enveda-casmi26/kernels/e3/build.py in github.com/yasumorishima/kaggle-competitions."})
if nnw > 0:
    assert base == "f465", "nn ports sanpier's neural rerank, written for the f465 frozen pipeline (same sha256)"
    _nnm = {f: open(os.path.join(HERE, "nn_port", f), encoding="utf-8").read()
            for f in ("export_evidence.py", "neural_scores.py", "submission.py", "ranking.py", "bundle.py")}
    NN_CELL = ("# ==== port (not ours; build.py nn): sanpier 'PubChem + Neural025 - LB 0.466' neural rerank of the final 25 ====\n"
               "# Modules copied unchanged (enveda-casmi26/kernels/e3/nn_port/SOURCE.txt). Runs after every base rule and every\n"
               "# cell marked ours; any failure keeps the submission as it was.\n"
               "import os as _nn_os, sys as _nn_sys, json as _nn_json, shutil as _nn_sh, subprocess as _nn_sp, gc as _nn_gc\n"
               "from pathlib import Path as _NNP\n"
               f"NN_MODULES = {_nnm!r}\n"
               "NN_PINS = {'features.py': 'a97ad9b3ab3711517864d56e497e1672cb29bb05683c72b52db9f9b0a17b1455', "
               "'model.py': '2547418857386d1c2513fd1ab6c70961e6a96e73d9d495bbfe3052197e69dc39', "
               "'config.json': '563fb2a2a81ca48ea094f9ab78c157a48a6e9a5503e85e6ce8f0fb3615c1cc03', "
               "'final_model.pt': '44436b2daec64373e66f9120dd2389c24fc83dd9430ebeeac18e3cb49dcb9642'}\n"
               f"NN_WEIGHT, NN_OFFSET = {nnw!r}, 3.0\n"
               "_nn_root = _NNP('/kaggle/working'); _nn_code = _nn_root / 'nn_code'; _nn_code.mkdir(exist_ok=True)\n"
               "_nn_sh.copy2(_nn_root / 'submission.csv', _nn_root / 'submission_before_nn.csv')\n"
               "try:\n"
               "    for _k, _v in NN_MODULES.items():\n"
               "        (_nn_code / _k).write_text(_v)\n"
               "    _nn_sys.path.insert(0, str(_nn_code))\n"
               "    from export_evidence import export as _nn_export\n"
               "    _nn_export(globals(), _nn_root)\n"
               "    from bundle import find_bundle as _nn_find\n"
               "    _nn_bundle = _nn_find('/kaggle/input', _nn_root, NN_PINS)\n"
               "    try:\n"
               "        import torch as _nn_t; _nn_gc.collect(); _nn_t.cuda.empty_cache()\n"
               "    except Exception:\n"
               "        pass\n"
               "    _nn_r = _nn_sp.run([_nn_sys.executable, str(_nn_code / 'neural_scores.py'), str(_nn_bundle), 'final_model.pt',\n"
               "                        str(_nn_root / 'frozen_candidate_evidence.parquet'), str(_nn_root / 'effective_query_spectra.parquet'),\n"
               "                        str(_nn_root / 'neural_candidate_features.parquet'), 'cuda'], cwd=str(_nn_root),\n"
               "                       capture_output=True, text=True, env={**_nn_os.environ, 'PYTHONPATH': str(_nn_code)})\n"
               "    print(_nn_r.stdout[-3000:], _nn_r.stderr[-3000:], flush=True)\n"
               "    assert _nn_r.returncode == 0, 'neural scoring failed'\n"
               "    from submission import apply as _nn_apply\n"
               "    NN_REPORT = _nn_apply(_nn_root / 'neural_candidate_features.parquet', _nn_root / 'submission_baseline0465.csv',\n"
               "                          _nn_root / 'submission.csv', weight=NN_WEIGHT, offset=NN_OFFSET)\n"
               "    print('NN_RERANK', _nn_json.dumps({k: NN_REPORT[k] for k in ('changed_rows', 'changed_top1', 'rows')}), flush=True)\n"
               "except Exception as _nn_e:\n"
               "    import traceback; traceback.print_exc()\n"
               "    _nn_sh.copy2(_nn_root / 'submission_before_nn.csv', _nn_root / 'submission.csv')\n"
               "    print('NN_RERANK failed, submission kept as before:', repr(_nn_e), flush=True)\n")
    cells.append(code_cell(NN_CELL))
pcins = _arg("pcins", "", str)   # ours (10-31, Opus audit 10-28 'A'), "K,N": PubChem mid-slot insertion (f465 only)
if pcins:
    assert base in ("f465", "p477"), "pcins reads the f465 PubChem channel (PC) and gated-merge inputs (BASE, LIB_TAU)"
    _pk, _pn = (int(x) for x in pcins.split(","))
if pcins and base == "p477":
    cells.append(code_cell('''# ==== ours (yasunorim, build.py pcins on base p477): inputs of the PubChem mid-slot insertion ====
# The insertion itself runs in the outer notebook after its final merge; here only the base's PubChem-only lists (PC)
# of the molecules it treats as library-weak (lib_max < LIB_TAU) are written out.
try:
    _dump = {}
    for _m, _b in BASE.items():
        _p = PC.get(str(_m)) or PC.get(_m)
        if _p and _p.get('pc') and float(_b[2]) < LIB_TAU:
            _dump[str(_m)] = list(_p['pc'])
    json.dump(_dump, open('/kaggle/working/ours_pcins_src.json', 'w'))
    print('PCINS SOURCE molecules', len(_dump), flush=True)
except Exception as _e:
    print('PCINS SOURCE FAILED', repr(_e), flush=True)
'''))
if pcins and base == "f465":
    PCI_CELL = f'''# ==== ours (yasunorim; inserted by enveda-casmi26/kernels/e3/build.py pcins -- every base cell is unchanged) ====
# PubChem mid-slot insertion (Opus plan audit 10-28, part A). The base's PubChem-only channel (PC: up to 25 structures per
# molecule outside the candidate pool, ordered by z(f.z of FPNet A+B+fold0) + popularity) reaches the final list only as
# a rank-1 promotion or through interleave slots that later stages push out; on the natural-product panel with the truth
# removed from the pool, f465 puts the truth in the top 25 for 99/250 molecules. Here, after every base rule: for the
# molecules the base itself treats as library-weak (lib_max < LIB_TAU), keep the final top K, then insert up to N PC
# structures with rank 1's molecular formula that are not already listed (metric identity), then the rest of the list,
# cut at 25. Any failure keeps the submission as it was (the commit run raises).
PCI_K, PCI_N = {_pk}, {_pn}
try:
    _p0 = time.time()
    _sp = '/kaggle/working/submission.csv'
    _sub = pd.read_csv(_sp, dtype=str, keep_default_na=False)
    _out, _st = [], dict(gated=0, lib_strong=0, no_pc=0, no_formula=0, inserted_mols=0, inserted_rows=0)
    for _m, _s in zip(_sub.molecule_id, _sub.smiles):
        _l = [x for x in str(_s).split(';') if x]
        _b = BASE.get(_m, BASE.get(int(_m)) if str(_m).isdigit() else None) if isinstance(BASE, dict) else None
        _p = PC.get(str(_m)) or PC.get(_m)
        if not _l or _l[0] == 'CCO' or _b is None:
            _out.append(_s); continue
        if float(_b[2]) >= LIB_TAU:
            _st['lib_strong'] += 1; _out.append(_s); continue
        if not _p or not _p.get('pc'):
            _st['no_pc'] += 1; _out.append(_s); continue
        _st['gated'] += 1
        _f1 = _form2(_l[0])
        if _f1 is None:
            _st['no_formula'] += 1; _out.append(_s); continue
        _ids = set(metric_identity(t) for t in _l)
        _ins = []
        for _c in _p['pc']:
            if len(_ins) >= PCI_N:
                break
            if _form2(_c) != _f1:
                continue
            _ci = metric_identity(_c)
            if _ci is None or _ci in _ids:
                continue
            _ids.add(_ci); _ins.append(_c)
        if not _ins:
            _out.append(_s); continue
        _st['inserted_mols'] += 1; _st['inserted_rows'] += len(_ins)
        _out.append(';'.join((_l[:PCI_K] + _ins + _l[PCI_K:])[:25]))
    _sub['smiles'] = _out
    assert _sub.smiles.map(lambda s: len(s.split(';'))).max() <= 25
    _sub.to_csv(_sp, index=False)
    print('PCINS K', PCI_K, 'N', PCI_N, _st, f'{{time.time()-_p0:.0f}}s', flush=True)
except Exception as _e:
    if not IS_RERUN:
        raise
    print('PCINS FAILED -> submission as is', repr(_e), flush=True)
'''
    cells.append(code_cell(PCI_CELL))
if base == "p477":   # the scratch-tree cleanup runs in the outer notebook, after its later stages
    cells[:] = [c for c in cells if not (c["cell_type"] == "code" and "drop scratch trees from /kaggle/working" in "".join(c["source"]))]
for c in cells:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
if base == "p477":
    # ours (10-31): our edits go into the frozen pipeline that busyaprime's notebook embeds (FROZEN_B64 + FROZEN_SHA256,
    # checked by its own runner); every outer cell is unchanged, our cells are appended after its final merge.
    import base64, hashlib
    # the outer notebook addresses frozen cells by index (cells[2] = bootstrap, FROZEN_STAGE numbers): drop our header
    # markdown so every base cell keeps its index; our code cells are appended after the last base cell only
    assert cells[0]["cell_type"] == "markdown" and "".join(cells[0]["source"]).startswith(f"# casmi26 {name} (yasunorim)")
    del cells[0]
    _fz = json.dumps(nb, separators=(",", ":")).encode("utf-8")   # compact (11-07: notebook size)
    _outer = json.load(open(os.path.join(HERE, f"outer_{outer}.ipynb"), encoding="utf-8"))
    _oc = _outer["cells"]
    if outer in ("g482", "a488", "k505", "g505", "r511", "m515", "j523", "g525", "x355", "k514", "d356"):   # ours: 'smoke' commit (12 visible molecules through every stage and our cells) instead of 'fast' (dummy file)
        _ic = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "COMMIT_MODE = 'fast'" in "".join(c["source"])]
        assert len(_ic) == 1, _ic
        _oc[_ic[0]]["source"] = "".join(_oc[_ic[0]]["source"]).replace("COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'   # ours (was 'fast')", 1)
    _i8 = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "FROZEN_B64 = " in "".join(c["source"])]
    assert len(_i8) == 1, _i8
    _s8 = "".join(_oc[_i8[0]]["source"])
    _ob = _s8.split("FROZEN_B64 = '", 1)[1].split("'", 1)[0]
    _osha = _s8.split("FROZEN_SHA256 = '", 1)[1].split("'", 1)[0]
    assert hashlib.sha256(base64.b64decode(_ob)).hexdigest() == _osha
    _gz = outer in ("m515", "c511", "v518", "i512", "j523", "g525", "x355", "k514", "d356", "k520", "k521", "k522", "t522", "z527", "s531") or bool(cg) or bool(nbr) or bool(nlc) or bool(fw) or bool(cc) or bool(fc) or bool(agree)   # ours (11-29; 11-30: also with cg and the 11-30 outers, the notebook passes 1 MB): e3m515-1 at 1,052 KB was refused by SaveKernel (400); gzip the frozen payload (sha256 stays that of the notebook)
    _s8 = _s8.replace(_ob, base64.b64encode(__import__("gzip").compress(_fz, 9, mtime=0) if _gz else _fz).decode("ascii")).replace(_osha, hashlib.sha256(_fz).hexdigest())
    _oc[_i8[0]]["source"] = _s8
    if _gz:
        _dl = "FROZEN.write_bytes(base64.b64decode(FROZEN_B64))"
        _idl = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and _dl in "".join(c["source"])]
        assert len(_idl) == 1, _idl
        _oc[_idl[0]]["source"] = "".join(_oc[_idl[0]]["source"]).replace(_dl, "FROZEN.write_bytes(__import__('gzip').decompress(base64.b64decode(FROZEN_B64)))   # ours: gzip payload", 1)
    if cpu:
        # ours (12-06, cpu build on the p477 outers k521 / k522): the outer passes device 'cuda' to its pinned helper
        # neural_scores.py three times (final lists, outsiders, outsiders public -- the last inside a compressed upstream
        # cell), and that module asserts CUDA. Edit the module once (CUDA if present, else the CPU) and re-pin its
        # SHA-256 (materialise_sources() checks it). Every other outer torch cell already picks 'cuda' only when
        # torch.cuda.is_available() (VT tier, ICE+GL fw cell, MultiCE, de novo, FPNet banks); the session cell's
        # gpu_name() returns 'none' without nvidia-smi.
        import ast as _ast
        _im = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "MODULES['neural_scores.py'] = " in "".join(c["source"])]
        assert len(_im) == 1, _im
        _sm = "".join(_oc[_im[0]]["source"])
        _ln = [l for l in _sm.split("\n") if l.startswith("MODULES['neural_scores.py'] = ")]
        assert len(_ln) == 1, len(_ln)
        _ns = _ast.literal_eval(_ln[0].split(" = ", 1)[1])
        assert hashlib.sha256(_ns.encode("utf-8")).hexdigest() in _sm, "neural_scores.py pin"
        _old_ns = "    if device=='cuda':assert torch.cuda.is_available(),'GPU required for neural scoring'\n"
        assert _ns.count(_old_ns) == 1, "neural_scores.py cuda assert"
        _ns2 = _ns.replace(_old_ns, "    if device=='cuda' and not torch.cuda.is_available():device='cpu';print('NEURAL no CUDA -> cpu (ours, cpu build)',flush=True)\n")
        _h_old, _h_new = hashlib.sha256(_ns.encode("utf-8")).hexdigest(), hashlib.sha256(_ns2.encode("utf-8")).hexdigest()
        assert _sm.count(_h_old) == 1 and _sm.count(_ln[0]) == 1
        _sm = _sm.replace(_ln[0], "MODULES['neural_scores.py'] = " + repr(_ns2)).replace(_h_old, _h_new)
        _oc[_im[0]]["source"] = _sm
        _nc = sum("".join(c["source"]).count("'cuda'],") for c in _oc if c["cell_type"] == "code")
        assert _nc == 2, ("plain outer neural-scorer calls with 'cuda'", _nc)   # + 1 inside the compressed upstream cell 8
    if onp:
        # ours (11-01, Opus audit part 2): the 0.479 final layer looks up pop / NP flags in dmitriigluzdov's pool_popularity.csv
        # (the public pool only). 56k structures of our own COCONUT table are not in it, so they got NP 0 although they are
        # COCONUT natural products. Build an extended copy (their rows: np_coconut 1, pop 0 = unknown, no library flag) and
        # point the final layer at it; any failure keeps the original table.
        assert outer in ("m479", "m480", "g482", "a488", "k505", "g505", "r511", "e102", "s520", "m515", "c511", "v518", "i512", "j523", "g525", "x355", "k514", "d356", "k520", "k521", "k522", "t522", "z527", "s531") and ownco, "onp extends the m479 final layer's prior table with our own COCONUT structures"
        _i17 = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "def _load_pop_prior(" in "".join(c["source"])]
        assert len(_i17) == 1, _i17
        _s17 = "".join(_oc[_i17[0]]["source"])
        _gold = "hits = sorted(glob.glob(str(input_root / '**/pool_popularity.csv'), recursive=True))"
        if outer in ("e102", "s520", "c511", "v518", "i512", "j523", "g525", "k520", "k521", "k522", "t522", "z527", "s531"):   # the e102 lineage filters sample_submission paths out of the same glob
            _gold = "hits = sorted(p for p in glob.glob(str(Path(input_root) / '**/pool_popularity.csv'), recursive=True) if 'sample_submission' not in Path(p).parts)"
        assert _s17.count(_gold) == 1, "onp anchor"
        _s17 = _s17.replace(_gold, "hits = sorted(glob.glob('/kaggle/working/ours_pop/pool_popularity.csv')) or " + _gold.split("= ", 1)[1] + "   # ours (onp)")
        _onp = """# ==== ours (yasunorim, build.py onp=1): our own COCONUT structures get the NP flag in the prior table ====
try:
    import glob as _g, pickle as _pk, pandas as _pd, os as _os
    _src = sorted(_g.glob('/kaggle/input/**/pool_popularity.csv', recursive=True))[0]
    _cols = ['inchikey14', 'pop', 'src_spectral_library', 'np_coconut', 'np_lotus', 'src_natural_product']
    _pt = _pd.read_csv(_src, usecols=_cols)
    _cm = [p for p in _g.glob('/kaggle/input/**/coco_meta.pkl', recursive=True) if 'own-coconut' in p][0]
    _keys = {str(k)[:14] for k in _pk.load(open(_cm, 'rb'))['keys']}
    _new = sorted(_keys - set(_pt['inchikey14']))
    _ex = _pd.DataFrame({'inchikey14': _new, 'pop': 0.0, 'src_spectral_library': 0, 'np_coconut': 1, 'np_lotus': 0, 'src_natural_product': 0})
    _os.makedirs('/kaggle/working/ours_pop', exist_ok=True)
    _pd.concat([_pt, _ex], ignore_index=True)[_cols].to_csv('/kaggle/working/ours_pop/pool_popularity.tmp', index=False)
    _os.replace('/kaggle/working/ours_pop/pool_popularity.tmp', '/kaggle/working/ours_pop/pool_popularity.csv')
    print('ONP: prior table', len(_pt), '+ own COCONUT structures', len(_ex), flush=True)
    del _pt, _ex, _keys, _new
except Exception as _e:
    print('ONP FAILED -> original prior table', repr(_e), flush=True)

"""
        _oc[_i17[0]]["source"] = _onp + _s17
    if arb:
        # ours (11-02, Opus audit 11-01 part 1 "rank-1 arbitration"): the final layer (cell 17) takes the fragment check's
        # rank-1 move p0 (p0 != v0, v0 = the V2 leader) as is and pins v0 at rank 2. Here, only for those molecules, two
        # votes that neither the V2 order nor the fragment check use decide which of p0 / v0 leads; the other goes to rank 2:
        #   lfrag  our learned peak credits (ours_lfrag, fitted listwise on same-formula train isomers) -- the outer process
        #          runs the check on the untrained base credits; lfrag reaches the V2 order only where GLACIER and ICEBERG
        #          gave no score (frozen fragment-gap cell)
        #   nl     our neutral-loss naive Bayes (ours_nl: precursor - peak = hexose, SO3, CO2, ...; rates measured on train);
        #          votes only past ARB_NL_TAU nats, i.e. when a diagnostic loss is seen
        # v0 leads when the summed vote is below 0 (lfrag against the move and nl not for it, or both against).
        # Any failure (or no move) leaves the 0.479 behaviour exactly.
        assert outer in ("m479", "m480", "g482", "a488", "k505", "g505", "r511", "e102", "s520", "m515", "c511", "v518", "i512", "j523", "g525", "x355", "k514", "d356", "k520", "k521", "k522", "t522", "z527", "s531"), "arb patches the m479 final layer (pxm_merge)"
        _i17 = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "def pxm_merge(" in "".join(c["source"])]
        assert len(_i17) == 1, _i17
        _s17 = "".join(_oc[_i17[0]]["source"])
        _arb_sub = [
            ("        if p[0] != v[0]:\n            leader = p[0]\n            rest = [s for s in c if s != p[0]]\n",
             "        _ours_rev = p[0] != v[0] and str(mid) in ARB_REVERT   # ours (arb): our votes keep the V2 leader\n"
             "        if p[0] != v[0]:\n            leader = v[0] if _ours_rev else p[0]\n            rest = [s for s in c if s != leader]\n"),
            ("        if PIN_OLD_LEADER and p[0] != v[0] and v[0] in rest and rest[0] != v[0]:\n            rest = [v[0]] + [x for x in rest if x != v[0]]\n",
             "        _ours_lose = p[0] if _ours_rev else v[0]   # ours (arb): the loser of the two leaders is pinned at rank 2\n"
             "        if PIN_OLD_LEADER and p[0] != v[0] and _ours_lose in rest and rest[0] != _ours_lose:\n            rest = [_ours_lose] + [x for x in rest if x != _ours_lose]\n"),
            ("    merged_tuples, counts = pxm_merge(*frames, ",
             "    _ours_arb(frames)   # ours (arb)\n    merged_tuples, counts = pxm_merge(*frames, "),
        ]
        for _o, _n in _arb_sub:
            assert _s17.count(_o) == 1, ("arb anchor", _o[:60])
            _s17 = _s17.replace(_o, _n)
        _arb = """# ==== ours (yasunorim, build.py arb=1): rank-1 arbitration of the fragment check's leader moves ====
ARB_REVERT, ARB_REPORT = set(), {}
ARB_LF_TAU, ARB_NL_TAU = 0.0, 1.0
_OURS_LFRAG_SRC = """ + repr(open(os.path.join(HERE, "ours_lfrag.py"), encoding="utf-8").read()) + """
_OURS_NL_SRC = """ + repr(open(os.path.join(HERE, "ours_nl.py"), encoding="utf-8").read()) + """


def _ours_arb(frames):
    \"\"\"Fill ARB_REVERT with the molecules whose fragment-check leader p0 loses to the V2 leader v0 on our votes.\"\"\"
    global ARB_REVERT, ARB_REPORT
    ARB_REVERT, rep = set(), dict(status='start', moved=0, revert=0, keep=0, lf_for=0, lf_against=0, nl_for=0, nl_against=0, no_spectra=0)
    try:
        import importlib.util as _iu, sys as _sys, os as _os
        _phys, _v2 = frames[0], frames[1]
        _moved = [(str(m), ps.split(';')[0], vs.split(';')[0]) for m, ps, vs in zip(_phys.molecule_id, _phys.smiles, _v2.smiles)
                  if ps.split(';')[0] != vs.split(';')[0]]
        rep['moved'] = len(_moved)
        if _moved:
            _d = ROOT / 'ours_arb'
            _d.mkdir(exist_ok=True)
            (_d / 'ours_lfrag.py').write_text(_OURS_LFRAG_SRC)
            (_d / 'ours_nl.py').write_text(_OURS_NL_SRC)
            def _load(name, path):
                sp = _iu.spec_from_file_location(name, str(path)); mo = _iu.module_from_spec(sp)
                _sys.modules[name] = mo; sp.loader.exec_module(mo); return mo
            _fr = _load('_ours_arb_frag', ROOT / 'frag_rescore.py')   # private copy: the check's module is not touched
            _load('_ours_arb_lfrag', _d / 'ours_lfrag.py').install(_fr)
            _nl = _load('_ours_arb_nl', _d / 'ours_nl.py')
            _q = pd.read_parquet(ROOT / 'effective_query_spectra.parquet')
            _q['molecule_id'] = _q.molecule_id.astype(str)
            _by = {m: g for m, g in _q.groupby('molecule_id', sort=False)}
            _cache, _rows = {}, []
            for mid, p0, v0 in _moved:
                g = _by.get(mid)
                if g is None or not len(g):
                    rep['no_spectra'] += 1; continue
                spec = [dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                             adduct=r.adduct, prec=float(r.precursor_mz), mode=1 if str(r.ionization_mode).lower() == 'positive' else -1)
                        for r in g.itertuples()][:16]
                vote, lf, nl = 0, [None, None], [None, None]
                try:
                    lf = _fr.score_molecule(spec, [p0, v0], cache=_cache)
                    if None not in lf:
                        dl = float(lf[0]) - float(lf[1])
                        if dl > ARB_LF_TAU: vote += 1; rep['lf_for'] += 1
                        elif dl < -ARB_LF_TAU: vote -= 1; rep['lf_against'] += 1
                except Exception as e:
                    rep['lf_error'] = repr(e)[:200]
                try:
                    seen = _nl.observed([(np.column_stack([x['mz'], x['it']]), x['prec']) for x in spec])
                    nl = [_nl.score(p0, seen), _nl.score(v0, seen)]
                    if None not in nl:
                        dn = float(nl[0]) - float(nl[1])
                        if dn > ARB_NL_TAU: vote += 1; rep['nl_for'] += 1
                        elif dn < -ARB_NL_TAU: vote -= 1; rep['nl_against'] += 1
                except Exception as e:
                    rep['nl_error'] = repr(e)[:200]
                if vote < 0:
                    ARB_REVERT.add(mid)
                _rows.append(dict(molecule_id=mid, p0=p0, v0=v0, lf_p0=lf[0], lf_v0=lf[1], nl_p0=nl[0], nl_v0=nl[1], vote=vote,
                                  leader='v0' if vote < 0 else 'p0'))
            rep['revert'] = len(ARB_REVERT); rep['keep'] = len(_moved) - len(ARB_REVERT)
            pd.DataFrame(_rows).to_csv(ROOT / 'ours_arb.csv', index=False)
        rep['status'] = 'applied'
    except Exception as e:
        ARB_REVERT = set()
        rep.update(status='failed_kept_0479', error=repr(e)[:300])
    ARB_REPORT = rep
    try:
        (ROOT / 'ours_arb.json').write_text(json.dumps(rep, indent=2))
    except Exception:
        pass
    print('ARB:', json.dumps(rep), flush=True)

"""
        _oc[_i17[0]]["source"] = _arb + _s17
    if pcins:
        _oc.append(code_cell(f'''# ==== ours (yasunorim; build.py pcins={pcins} on base p477 -- every outer cell above is unchanged) ====
# PubChem mid-slot insertion (Opus plan audit 10-28, part A), after the final merge: for the molecules the frozen
# pipeline treats as library-weak, keep the final top {_pk}, insert up to {_pn} of its PubChem-only structures (PC order)
# with rank 1's molecular formula that are not listed yet (InChIKey first block), then the rest, cut at 25.
# Any failure keeps the submission as it was.
PCI_K, PCI_N = {_pk}, {_pn}
try:
    from rdkit import Chem as _Ch
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _CMF
    _mc = {{}}
    def _mol(s):
        if s not in _mc:
            try:
                _mc[s] = _Ch.MolFromSmiles(s)
            except Exception:
                _mc[s] = None
        return _mc[s]
    def _fm(s):
        m = _mol(s); return _CMF(m) if m is not None else None
    def _ik(s):
        m = _mol(s)
        try:
            return _Ch.MolToInchiKey(m)[:14] if m is not None else None
        except Exception:
            return None
    _src = json.load(open(ROOT / 'ours_pcins_src.json'))
    _sub = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
    _out, _st = [], dict(gated=0, inserted_mols=0, inserted_rows=0)
    for _m, _s in zip(_sub.molecule_id, _sub.smiles):
        _l = [x for x in str(_s).split(';') if x]
        _pc = _src.get(str(_m))
        if not _pc or not _l or _l[0] == 'CCO':
            _out.append(_s); continue
        _st['gated'] += 1
        _f1 = _fm(_l[0])
        _ids = set(_ik(t) for t in _l) | set(_l)
        _ins = []
        for _c in _pc:
            if len(_ins) >= PCI_N:
                break
            if _f1 is None or _fm(_c) != _f1 or _c in _ids:
                continue
            _k = _ik(_c)
            if _k is None or _k in _ids:
                continue
            _ids.add(_k); _ids.add(_c); _ins.append(_c)
        if not _ins:
            _out.append(_s); continue
        _st['inserted_mols'] += 1; _st['inserted_rows'] += len(_ins)
        _out.append(';'.join((_l[:PCI_K] + _ins + _l[PCI_K:])[:25]))
    _new = _sub.assign(smiles=_out)
    assert _new.smiles.str.split(';').map(len).between(1, 25).all()
    assert _new.smiles.str.split(';').map(lambda a: all(bool(x) for x in a) and len(set(a)) == len(a)).all()
    _tmp = ROOT / 'submission.pcins.tmp'
    _new.to_csv(_tmp, index=False); os.replace(_tmp, ROOT / 'submission.csv')
    print('PCINS K', PCI_K, 'N', PCI_N, _st, flush=True)
except Exception as _e:
    if not IS_RERUN:
        raise
    print('PCINS FAILED -> submission as is', repr(_e), flush=True)
'''))
    if ae:
        assert outer in ("m479", "m480", "g482", "a488", "k505", "g505", "r511", "e102", "s520", "m515", "c511", "v518", "i512", "j523", "g525", "x355", "k514", "d356", "k520", "k521", "k522", "t522", "z527", "s531"), "ae runs after the m479/m480 final merge"
        _ae_lib_src = open(os.path.join(HERE, "..", "..", "eval", "ae", "build_lib.py"), encoding="utf-8").read()
        _oc.append(code_cell("""# ==== ours (yasunorim; build.py ae=1 -- every outer cell above is unchanged): analog-edit structure at rank 2 ====
# Idea credited to heliosli's r3p overlay (public notebook heliosli/casmi26-0-481, cell 24); our own code (ours_ae.py):
# all 10 test adducts, his 19 modifications + H2 and NH edits, our library index built here from train.parquet
# (eval/ae/build_lib.py), several analogs vote for a product, ties broken by our fragment explanation (ours_frag).
# Per molecule: analogs in the same ionization mode and adduct whose precursor differs by one modification with modified
# cosine >= AE_TAU; their single edits that are in neither the list nor the pipeline's pools are the products. Insert the
# winner at rank 2 only when the products are few (<= AE_NMAX) or two analogs agree (simulation 11-04 on 3,000 hidden
# enveda-180 molecules: hit 0.20 there vs 0.06 with many products). Rank 1 and the order of the rest are unchanged; the
# list stays at 25. Time guard 8.2 h after NB_T0; any failure leaves the submission as it was.
AE_TAU, AE_NMAX = """ + repr(aetau) + ", " + repr(aenmax) + """
_OURS_AE_SRC = """ + repr(open(os.path.join(HERE, "ours_ae.py"), encoding="utf-8").read()) + """
_OURS_FRAG_SRC = """ + repr(open(os.path.join(HERE, "ours_frag.py"), encoding="utf-8").read()) + """
_OURS_AELIB_SRC = """ + repr(_ae_lib_src) + """
AE_V, AE_P = """ + repr(aev) + ", " + repr(aep) + """
AE_R1, AE_R1LIB = """ + repr(aer1) + ", " + repr(aer1lib) + """   # rank 1 when p >= AE_R1 and own library match < AE_R1LIB (simulation: p >= 0.5 hits 0.57, answer in the pool 1%)
_OURS_AESITE_SRC = """ + (repr(open(os.path.join(HERE, "ours_aesite.py"), encoding="utf-8").read()) if aev else "''") + """
_OURS_AESITE_MODEL_Z = """ + (repr(__import__("base64").b64encode(__import__("zlib").compress(open(os.path.join(HERE, "..", "..", "eval", "ae", "ae_site_model.txt"), "rb").read(), 9)).decode("ascii")) if aev else "''") + """   # zlib + base64 (notebook size)
try:
    import os as _os, sys as _sys, json as _js, glob as _g, time as _t, importlib as _il
    import numpy as _np, pandas as _pd
    _a0 = _t.time()
    if _t.time() - NB_T0 > 8.2 * 3600:
        raise TimeoutError('ae skipped: session past 8.2 h')
    _md = '/kaggle/working/ours_mods'
    _os.makedirs(_md, exist_ok=True)
    for _n, _src in (('ours_ae.py', _OURS_AE_SRC), ('ours_frag.py', _OURS_FRAG_SRC), ('ours_aelib.py', _OURS_AELIB_SRC),
                     ('ours_aesite.py', _OURS_AESITE_SRC)):
        open(_os.path.join(_md, _n), 'w').write(_src)
    if _md not in _sys.path:
        _sys.path.insert(0, _md)
    import ours_ae as _ae, ours_frag as _of, ours_aelib as _al
    if AE_V:   # ae v1: learned pick among the products (LightGBM fitted on simulated enveda-180 molecules, eval/ae/site_fit.py)
        import ours_aesite as _as, lightgbm as _lgb
        import zlib as _zl, base64 as _b64
        _asm = _lgb.Booster(model_str=_zl.decompress(_b64.b64decode(_OURS_AESITE_MODEL_Z)).decode('utf-8'))
    _ld = '/kaggle/working/ours_mods/aelib'
    _al.main(str(COMP / 'train.parquet'), _ld)
    _st = _pd.read_parquet(_ld + '/ae_struct.parquet')
    _lib = _ae.Library(_ld + '/ae_lib.npz', _st.smiles.tolist(), _pd.read_parquet(_ld + '/ae_groups.parquet').group.tolist())
    _te = _pd.read_parquet(str(COMP / 'test.parquet'))
    _sp = ROOT / 'submission.csv'
    _sub = _pd.read_csv(_sp, dtype=str, keep_default_na=False)
    from rdkit import Chem as _Ch
    def _k14(s):
        try:
            m = _Ch.MolFromSmiles(s)
            return _Ch.MolToInchiKey(m)[:14] if m is not None else None
        except Exception:
            return None
    _pool = {}
    _evp = ROOT / 'frozen_candidate_evidence.parquet'
    if _evp.is_file():
        _ev = _pd.read_parquet(_evp)
        _kc = 'metric_key' if 'metric_key' in _ev.columns else None
        for _m, _gr in _ev.groupby(_ev['molecule_id'].astype(str)):
            _pool[_m] = set(_gr[_kc].dropna().astype(str)) if _kc else {x for x in map(_k14, _gr['smiles'].astype(str)) if x}
    for _fn, _kk in (('pc_lists.json', ('pc_keys',)), ('eng_lists.json', ('keys',))):
        _fp = ROOT / _fn
        if _fp.is_file():
            for _m, _v in _js.load(open(_fp)).items():
                if isinstance(_v, dict):
                    for _x in _kk:
                        _pool.setdefault(str(_m), set()).update(str(y) for y in (_v.get(_x) or []) if y)
    _st_ = dict(rows=len(_sub), with_spectra=0, gated=0, inserted=0, few=0, voted=0, no_new=0, many=0, errors=0,
                pool_molecules=len(_pool), lib_seconds=round(_t.time() - _a0, 1))
    _out = []
    _bym = {str(m): g for m, g in _te.groupby(_te['molecule_id'].astype(str))}
    for _m, _s in zip(_sub['molecule_id'].astype(str), _sub['smiles'].astype(str)):
        _l = [x for x in _s.split(';') if x]
        _rows = _bym.get(_m)
        if _rows is None or not _l or _t.time() - NB_T0 > 8.4 * 3600:
            _out.append(_s); continue
        try:
            _q = _ae.query_specs(zip(_rows.ionization_mode, _rows.adduct, _rows.precursor_mz, _rows.ms2_mzs, _rows.ms2_normalized_intensities))
            if not _q:
                _out.append(_s); continue
            _st_['with_spectra'] += 1
            _fr = [(_np.c_[_np.asarray(a, float), _np.asarray(b, float)], float(p), _of.polarity_of(ad, md))
                   for md, ad, p, a, b in zip(_rows.ionization_mode, _rows.adduct, _rows.precursor_mz, _rows.ms2_mzs, _rows.ms2_normalized_intensities)]
            _ex = set(_pool.get(_m, set())) | {x for x in map(_k14, _l) if x}
            if AE_V:
                _X, _inf = _as.product_rows(_lib, _q, _fr, _of, exclude=_ex, tau=AE_TAU)
                if _X is None:
                    _smi = None
                else:
                    _pp = _asm.predict(_X)
                    _j = int(_np.argmax(_pp))
                    _inf['p'] = float(_pp[_j])
                    _smi = _inf['smiles'][_j] if _pp[_j] >= AE_P else None
                    _st_['below_p'] = _st_.get('below_p', 0) + int(_pp[_j] < AE_P)
                if _smi is not None:
                    _st_['inserted'] += 1
                    _st_['gated'] += 1
                    if AE_R1 and _inf['p'] >= AE_R1:
                        _lm = 0.0   # own library match: best plain modified cosine (shift 0) at the same precursor and group
                        for _gq, _pq, _qm, _qi in _q:
                            _gi = _lib.gid.get(_gq)
                            if _gi is None:
                                continue
                            _rr, _pr = _lib.by_g[_gi]
                            for _tt in range(_np.searchsorted(_pr, _pq - 0.005), _np.searchsorted(_pr, _pq + 0.005)):
                                _r = _rr[_tt]; _nl = int(_lib.n[_r])
                                _lm = max(_lm, _ae.modcos(_qm, _qi, _lib.mz[_r, :_nl].astype(_np.float64), _lib.it[_r, :_nl].astype(_np.float64), 0.0, 0.01))
                        if _lm < AE_R1LIB:
                            _st_['rank1'] = _st_.get('rank1', 0) + 1
                            _out.append(';'.join(([_smi] + [x for x in _l if x != _smi])[:25])); continue
                        _st_['r1_lib_blocked'] = _st_.get('r1_lib_blocked', 0) + 1
                    _out.append(';'.join(([_l[0], _smi] + [x for x in _l[1:] if x != _smi])[:25])); continue
                _st_['gated'] += int(bool(_inf.get('gate')))
                _out.append(_s); continue
            _smi, _inf = _ae.propose_v(_lib, _q, _fr, _of, exclude=_ex, tau=AE_TAU, mode='vote')
            if _inf.get('gate'):
                _st_['gated'] += 1
            if _smi is None:
                _st_['no_new'] += int(bool(_inf.get('gate')))
                _out.append(_s); continue
            _few, _vot = _inf.get('n_new', 99) <= AE_NMAX, _inf.get('votes', 1) >= 2
            if not (_few or _vot):
                _st_['many'] += 1
                _out.append(_s); continue
            _st_['few'] += int(_few); _st_['voted'] += int(_vot); _st_['inserted'] += 1
            _out.append(';'.join(([_l[0], _smi] + [x for x in _l[1:] if x != _smi])[:25]))
        except Exception as _e:
            _st_['errors'] += 1
            _out.append(_s)
    _new = _sub.assign(smiles=_out)
    assert _new.smiles.str.split(';').map(len).between(1, 25).all()
    assert _new.smiles.str.split(';').map(lambda a: all(bool(x) for x in a) and len(set(a)) == len(a)).all()
    _tmp = ROOT / 'submission.ae.tmp'
    _new.to_csv(_tmp, index=False); _os.replace(_tmp, _sp)
    _st_['seconds'] = round(_t.time() - _a0, 1)
    (ROOT / 'ours_ae.json').write_text(_js.dumps(_st_))
    print('AE', _js.dumps(_st_), flush=True)
except Exception as _e:
    if not IS_RERUN:
        raise
    print('AE FAILED -> submission as is', repr(_e), flush=True)
"""))
    _oc.append(code_cell("""# ==== ours (yasunorim): drop scratch trees from /kaggle/working (the output listing is paged at 500 files) ====
import os as _os, shutil as _sh
import glob as _gl
# 11-28 (e3r511-1): the r511 base leaves the external spectral library arrays (external_reference_*/spec_*.npy), model
# copies and caches in /kaggle/working; the output download in GHA stopped inside them and never reached submission.csv
for _d in ['ice_site', 'gl_site', '__pycache__', 'ours_mods', 'ours_pop', 'numba_cache', 'ours_bundle', 'vt_channel', 'work',
           'smoke_comp', 'v43_v4code', 'eng', 'gl_work', 'ice_work', 'n1_work', 'p2s_code'] + [_os.path.basename(_x) for _x in _gl.glob('/kaggle/working/external_reference_*')]:
    _p = _os.path.join('/kaggle/working', _d)
    if _os.path.isdir(_p):
        _sh.rmtree(_p, ignore_errors=True)
for _x in _gl.glob('/kaggle/working/*.parquet') + _gl.glob('/kaggle/working/*.npy') + _gl.glob('/kaggle/working/*.pt'):
    try:
        if _os.path.getsize(_x) > 20_000_000: _os.remove(_x)
    except OSError:
        pass
_n = sum(len(f) for _, _, f in _os.walk('/kaggle/working'))
print('files left in /kaggle/working', _n, '| submission.csv', _os.path.isfile('/kaggle/working/submission.csv'), flush=True)
"""))
    if cg:   # 11-30: public CONGENER cell (reads submission.csv + the outer's evidence files) before our scratch cleanup
        assert outer in ("r511", "e102", "s520", "m515", "c511", "v518", "i512", "j523", "g525") and "drop scratch trees from /kaggle/working" in "".join(_oc[-1]["source"]), outer
        _oc.insert(len(_oc) - 1, code_cell(open(os.path.join(HERE, "pub_congener.py"), encoding="utf-8").read()))
    if ps:   # 12-03, ours: the parent-spectrum VT cell of i512 replaces the outer's own VT cell (identical code otherwise: VT_RULE, vt_core / vt_runner / kit files, merge)
        assert outer in ("k514", "x355", "c511"), outer
        _vh = "# ===== VIRTUAL NATURAL-PRODUCT TIER (casmi26-vt0) ====="
        _ivt = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith(_vh)]
        assert len(_ivt) == 1, _ivt
        _vi = [c for c in json.load(open(os.path.join(HERE, "outer_i512.ipynb"), encoding="utf-8"))["cells"] if c["cell_type"] == "code" and "".join(c["source"]).startswith(_vh)]
        assert len(_vi) == 1 and "'PS': {" in "".join(_vi[0]["source"]) and "'PS'" not in "".join(_oc[_ivt[0]]["source"])
        _oc[_ivt[0]]["source"] = "".join(_vi[0]["source"]).rstrip("\n") + "\n# ours (build.py ps=1): this cell is ishankarnick v3's VT cell (parent-spectrum evidence), in place of the outer's own VT cell\n"
    if nlc:   # 12-01: public NLC cell before the virtual tier (which must stay the last ranking step)
        assert outer == "i512", outer
        _ivt = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith("# ===== VIRTUAL NATURAL-PRODUCT TIER")]
        assert len(_ivt) == 1, _ivt
        _oc.insert(_ivt[0], code_cell(open(os.path.join(HERE, "pub_nlc.py"), encoding="utf-8").read()))
    if agree:   # 12-02, ours: VT x analog agreement (kaggle-notes #21) right after the virtual tier cell (reads vt_lists.json + submission_before_vt.csv)
        assert outer in ("i512", "k514", "x355", "c511"), outer   # 12-03: k514 / x355 / c511 carry the same VT cell code (vt_core.merge, VT_RULE, VT_CFG; without PS unless ps=1)
        _ivt = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith("# ===== VIRTUAL NATURAL-PRODUCT TIER")]
        assert len(_ivt) == 1, _ivt
        _ags = open(os.path.join(HERE, "ours_agree.py"), encoding="utf-8").read()
        _agm = open(os.path.join(HERE, "..", "..", "eval", "ae", "agree_model.txt"), "rb").read()
        _emb = ("AG_W, AG_TAU, AG_LIB, AG_BUDGET_S, AG_MAX_H = " + repr(agw) + ", 0.7, 0.8, 1800.0, 7.9\n"
                "_AG_AE_SRC = " + repr(open(os.path.join(HERE, "ours_ae.py"), encoding="utf-8").read()) + "\n"
                "_AG_FRAG_SRC = " + repr(open(os.path.join(HERE, "ours_frag.py"), encoding="utf-8").read()) + "\n"
                "_AG_AELIB_SRC = " + repr(open(os.path.join(HERE, "..", "..", "eval", "ae", "build_lib.py"), encoding="utf-8").read()) + "\n"
                "_AG_WIN_SRC = " + repr(open(os.path.join(HERE, "ours_agwin.py"), encoding="utf-8").read()) + "\n"
                "_AG_MODEL_Z = " + repr(__import__("base64").b64encode(__import__("zlib").compress(_agm, 9)).decode("ascii")) + "   # zlib + base64 LightGBM text (tools/agree_fit.py)")
        assert _ags.count("# @@EMBED@@") == 1
        _oc.insert(_ivt[0] + 1, code_cell(_ags.replace("# @@EMBED@@", _emb)))
    if nbr:   # 12-01: public linked-neighbour analogue cell (reads submission.csv + frozen_candidate_evidence.parquet) before our scratch cleanup
        assert outer in ("r511", "e102", "s520", "m515", "c511", "v518", "i512") and "drop scratch trees from /kaggle/working" in "".join(_oc[-1]["source"]), outer
        _oc.insert(len(_oc) - 1, code_cell(open(os.path.join(HERE, "pub_neighbour.py"), encoding="utf-8").read()))
    if fc:   # 12-03: public bounded shortlist reranker, formula_consensus mode, before the fw cell (0516(e) order: overlay then ICE+GL)
        assert not cc and "drop scratch trees from /kaggle/working" in "".join(_oc[-1]["source"]), outer
        if outer in ("k514", "x355"):   # 12-03: these outers carry the fw cell natively (k514: v2 = pub_icegl2.py; x355: v1) -> fc goes right before it
            assert not fw, "k514 / x355 already end with the forward-model isomer fusion cell"
            _ifw = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith("# ===== Forward MS/MS Isomer Fusion")]
            assert len(_ifw) == 1, _ifw
            _fcpos = _ifw[0]
        else:   # i512 / c511 / j523: fc before the fw cell that build.py appends next
            assert fw and outer in ("i512", "c511", "j523"), outer
            _fcpos = len(_oc) - 1
        _fcs = open(os.path.join(HERE, "pub_cc.py"), encoding="utf-8").read()
        _ccl = "print(apply_overlay('corroborated_challenger', Path('/kaggle/working/submission.csv'), Path(COMP), Path('/kaggle/input')))"
        assert _fcs.count(_ccl) == 1
        _fcl = _ccl.replace("corroborated_challenger", "formula_consensus")
        _fcs = _fcs.replace(_ccl, "try:   # ours: fail closed (the cell writes submission.csv only after its own checks; any error keeps the file as it is)\n"
                            "    " + _fcl + "\nexcept Exception as _fc_e:\n    print('FC FAILED -> submission as is', repr(_fc_e), flush=True)")
        _oc.insert(_fcpos, code_cell(_fcs))
    if fw:   # 12-02: public forward-model isomer fusion v2 (reads submission.csv, permutes only within same-formula groups of the top 25) as the last ranking step, before our scratch cleanup
        assert outer in ("i512", "j523", "c511") and "drop scratch trees from /kaggle/working" in "".join(_oc[-1]["source"]), outer
        _oc.insert(len(_oc) - 1, code_cell(open(os.path.join(HERE, "pub_icegl2.py"), encoding="utf-8").read()))
    if cc:   # 12-02: public corroborated-challenger reranker (reads submission.csv, the pool / popularity tables) after fw, before our scratch cleanup
        assert fw and outer == "i512" and "drop scratch trees from /kaggle/working" in "".join(_oc[-1]["source"]), outer
        _ccs = open(os.path.join(HERE, "pub_cc.py"), encoding="utf-8").read()
        _ccl = "print(apply_overlay('corroborated_challenger', Path('/kaggle/working/submission.csv'), Path(COMP), Path('/kaggle/input')))"
        assert _ccs.count(_ccl) == 1
        _ccs = _ccs.replace(_ccl, "try:   # ours: fail closed (the cell writes submission.csv only after its own checks; any error keeps the file as it is)\n"
                            "    " + _ccl + "\nexcept Exception as _cc_e:\n    print('CC FAILED -> submission as is', repr(_cc_e), flush=True)")
        _oc.insert(len(_oc) - 1, code_cell(_ccs))
    if fcoff:   # 12-03, ours: drop k520's native formula_consensus overlay cell (pair control for fc)
        assert outer == "k520" and not fc, outer
        _ifc = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith('"""Bounded shortlist rerankers') and "formula_consensus" in "".join(c["source"])]
        assert len(_ifc) == 1, _ifc
        del _oc[_ifc[0]]
    if outer == "z527":   # 12-07, ours: anchors of the 0.527 late stage (jnliang e160 + N12), all asserted; parts the base already has are refused
        assert not (an2 or acr or strat or dualfp or sp524 or fc or fcoff or fw or cc), "z527 already carries AN2 / STRAT / the fused ICE+GL cell (or the part needs k52x's fw cell)"
        _iz = {k: [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith(p)] for k, p in (
            ("snap", "# ours: snapshot of the answer lists right before the overlay"), ("e160", "# Cell 36: e160_0524_strat_k1_6p_h1n1"),
            ("weak", "# ===== Ours: the weak group (helper)"), ("strat", "# ===== Ours (STRAT): the late stages by molecule group"),
            ("proof", "import csv as _v66ag_csv, json as _v66ag_json"))}
        assert all(len(v) == 1 for v in _iz.values()) and _iz["snap"][0] + 1 == _iz["e160"][0] < _iz["weak"][0] < _iz["strat"][0] < _iz["proof"][0] == len(_oc) - 2, _iz
        assert hashlib.sha256("".join(_oc[_iz["e160"][0]]["source"]).encode("utf-8")).hexdigest() == "dd26002081cb747d1ad062bf3a03d5d1faf630a17e2a9cfa45bc6dfa0bf1f141", "z527 late-stage cell changed"
        for _k, _f in (("snap", "pub_strat_snap.py"), ("weak", "pub_strat_weak.py"), ("strat", "pub_strat.py")):
            assert "".join(_oc[_iz[_k][0]]["source"]) == open(os.path.join(HERE, _f), encoding="utf-8").read(), ("z527 cell differs from", _f)
    if outer == "s531":   # 12-07, ours: anchors of the 0.531 late stage (z527 + state export + sanpier's neural rank-1 swap), all asserted; only mlibs is allowed
        assert not (an2 or acr or strat or dualfp or sp524 or fc or fcoff or fw or cc or mce or mcey or sdr or dn or mlib), "s531: only mlibs / e1 / drl / armc are placed on it (other late parts are not checked against its rank-1 swap)"
        _iz = {k: [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith(p)] for k, p in (
            ("snap", "# ours: snapshot of the answer lists right before the overlay"), ("e160", "# Cell 36: e160_0524_strat_k1_6p_h1n1"),
            ("weak", "# ===== Ours: the weak group (helper)"), ("strat", "# ===== Ours (STRAT): the late stages by molecule group"),
            ("swap", "# ===== ours (7 Dec, real attempt from council branch C2, arm a): NEURAL RANK-1 SWAP on the 0.527 ====="),
            ("proof", "import csv as _v66ag_csv, json as _v66ag_json"))}
        assert all(len(v) == 1 for v in _iz.values()) and _iz["snap"][0] + 1 == _iz["e160"][0] < _iz["weak"][0] < _iz["strat"][0] == _iz["swap"][0] - 2 and _iz["swap"][0] + 1 == _iz["proof"][0] == len(_oc) - 2, _iz
        assert _oc[_iz["swap"][0] - 1]["cell_type"] == "markdown"
        for _k, _h in (("e160", "e6ba0361"), ("swap", "d89dd232")):
            assert hashlib.sha256("".join(_oc[_iz[_k][0]]["source"]).encode("utf-8")).hexdigest().startswith(_h), ("s531 cell changed", _k)
        for _k, _f in (("snap", "pub_strat_snap.py"), ("weak", "pub_strat_weak.py"), ("strat", "pub_strat.py")):
            assert "".join(_oc[_iz[_k][0]]["source"]) == open(os.path.join(HERE, _f), encoding="utf-8").read(), ("s531 cell differs from", _f)
        if armc:   # 12-08: banany338 v27's swap cell replaces sanpier's (only its arm-c lines differ; asserted by both hashes)
            assert hashlib.sha256("".join(_oc[_iz["swap"][0]]["source"]).encode("utf-8")).hexdigest().startswith("d89dd232")
            _acs = open(os.path.join(HERE, "pub_armc_swap.py"), encoding="utf-8").read()
            assert hashlib.sha256(_acs.encode("utf-8")).hexdigest() == "dd986c3db0040bb585ae941c9eb12af5d4d7b39a81504aab35ba74bf62452810", "not banany338 v27 swap cell"
            _oc[_iz["swap"][0]]["source"] = _acs
        if drl:   # 12-08: DreaMS mid-list cell right after the swap cell (before the V66AG proof cell); runs after mlibs / e1 are refused
            assert not (mlibs or e1 or cpu), "drl: alone on s531 (GPU)"
            _drs = open(os.path.join(HERE, "pub_dreams_v4.py"), encoding="utf-8").read()
            assert hashlib.sha256(_drs.encode("utf-8")).hexdigest() == "81f8c67843418f35122a63d0464b9301864b8beb537b19e51bd736449b84aafb", "not the public DreaMS v4 cell (coder057 exp498)"
            _l0 = "    _rows_changed = 0; _scored_rows = 0; _hit = 0; _miss = 0\n"; _l1 = "    _tmp = _SUB.with_name('submission.dreamscos.tmp.csv')\n"
            assert _drs.count(_l0) == 1 and _drs.count(_l1) == 1
            _drs = _drs[:_drs.index(_l0)] + open(os.path.join(HERE, "ours_drl.py"), encoding="utf-8").read() + _drs[_drs.index(_l1):]
            _t0l = "try:\n    import base64, os, sys, json, math, shutil, time, importlib.util\n"
            assert _drs.count(_t0l) == 1
            _drs = _drs.replace(_t0l, "try:\n    import time as _drl_t\n    assert not (isinstance(globals().get('NB_T0'), (int, float)) and _drl_t.time() - float(NB_T0) > 8.0 * 3600), 'drl: session time guard (8 h)'\n" + _t0l[5:])
            _drs = "# ours (12-08, drl): public DreaMS v4 cell (coder057 exp498 cell 42) with its list loop replaced by ours_drl.py (rank 1 locked, no union)\n" + _drs
            _bl = __import__("re").findall(r"_BKP\.write_text\(base64\.b64decode\('([A-Za-z0-9+/=]{1000,})'\)\.decode\('utf-8'\)\)", _drs)
            assert len(_bl) == 1 and _drs.count(_bl[0]) == 1   # notebook size (< 1 MB): the DreaMS backbone source goes in zlib form, same text
            _drs = _drs.replace("base64.b64decode('" + _bl[0] + "').decode('utf-8')", "__import__('zlib').decompress(base64.b64decode('" + base64.b64encode(__import__("zlib").compress(base64.b64decode(_bl[0]), 9)).decode("ascii") + "')).decode('utf-8')")
            compile(_drs, "ours_drl_cell.py", "exec")
            _drz = base64.b64encode(__import__("zlib").compress(_drs.encode("utf-8"), 9)).decode("ascii")
            _oc.insert(_iz["swap"][0] + 1, code_cell("# ours (12-08, drl): DreaMS mid-list cell, zlib + base64 for the 1 MB notebook limit (public DreaMS v4 cell of coder057 exp498 + ours_drl.py)\n"
                                                    "import base64 as _drl_b64, zlib as _drl_z\n_DRL_Z = '" + _drz + "'\n"
                                                    "exec(compile(_drl_z.decompress(_drl_b64.b64decode(_DRL_Z)).decode('utf-8'), 'ours_drl_cell.py', 'exec'), globals())\n"))
    if an2 or acr or (sdr and outer != "z527"):   # 12-04: parts from the public 0.521 lineage (V66AG outers only: analog cell + fw cell as in kozykappa 0.520 / 0.521)
        assert outer in ("k520", "k521", "k522") and not (an2 and acr) and "drop scratch trees from /kaggle/working" in "".join(_oc[-1]["source"]), outer
        _ifw = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith("# ===== Forward MS/MS Isomer Fusion v2 (guarded)")]
        assert len(_ifw) == 1, _ifw
        if an2 or acr:   # both read extra fields of analog_cands.json, written by their author's version of the V66AG analog cell
            _ian = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "# ===== ANALOG CHANNEL (own wo" in "".join(c["source"])[:120]]
            assert len(_ian) == 1 and hashlib.md5("".join(_oc[_ian[0]]["source"]).encode()).hexdigest().startswith("49db92cc"), _ian
            _oc[_ian[0]]["source"] = open(os.path.join(HERE, "pub_an2_analog.py" if an2 else "pub_acr_analog.py"), encoding="utf-8").read()
        if an2:
            _oc.insert(_ifw[0], code_cell(open(os.path.join(HERE, "pub_an2.py"), encoding="utf-8").read()))
            _ifw[0] += 1
        if acr:
            _acs = open(os.path.join(HERE, "pub_acr.py"), encoding="utf-8").read()
            assert _acs.rstrip().endswith("\nacr_run()")
            _acs = _acs.rstrip()[:-len("acr_run()")] + ("try:   # ours: fail closed in the scoring rerun (acr_run writes submission.csv only through tmp + replace)\n"
                    "    acr_run()\nexcept Exception as _acr_e:\n    if not globals().get('IS_RERUN'):\n        raise\n"
                    "    print('ACR FAILED -> submission as is', repr(_acr_e), flush=True)\n")
            _oc.insert(_ifw[0], code_cell(_acs))
            _ifw[0] += 1
            _oc.insert(_ifw[0] + 1, code_cell("try:   # ours: report only\n" + "".join("    " + l + "\n" for l in open(os.path.join(HERE, "pub_acr_verify.py"), encoding="utf-8").read().rstrip("\n").split("\n"))
                                              + "except Exception as _acrv_e:\n    print('ACR verify skipped', repr(_acrv_e), flush=True)\n"))
        if sdr:   # after the fw cell (and the ACR report), before our scratch cleanup
            _oc.insert(len(_oc) - 1, code_cell(open(os.path.join(HERE, "pub_sdr.py"), encoding="utf-8").read()))
    if dualfp:   # 12-04: exp420's dualfp block in the fw cell, public code unchanged; the result equals exp420 v1 cell 37 byte for byte
        assert outer in ("k520", "k521"), outer   # not k522: its fw cell carries the rank-1 lock (FUSE_KEEP1) and the anchor would match only the else branch
        _ifw = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith("# ===== Forward MS/MS Isomer Fusion v2 (guarded)")]
        assert len(_ifw) == 1, _ifw
        _fws = "".join(_oc[_ifw[0]]["source"])
        _dfp = open(os.path.join(HERE, "pub_dualfp.py"), encoding="utf-8").read().split("\n", 1)[1]   # drop our credit line
        _dfp = "".join(("            " + l if l.strip() else l) for l in _dfp.splitlines(True))
        _a1, _a2 = "            _new_preds, _n_reranked, _n_r1_moved = [], 0, 0\n", "                _reordered = [_top25[i] for i in _order]\n"
        assert _fws.count(_a1) == 1 and _fws.count(_a2) == 1
        _fws = _fws.replace(_a1, "\n" + _dfp + "\n" + _a1).replace(_a2, "                _reordered = _nn_dualfp_unlocked([_top25[i] for i in _order], _ice_m, _gl_m)\n")
        if outer == "k521":
            assert __import__("hashlib").sha256(_fws.encode("utf-8")).hexdigest() == "0570b35bb404e004fd3518abc40efa8d406e80d1180fddaa1a3707b6164069c8", "not exp420 cell 37"
        _oc[_ifw[0]]["source"] = _fws
    if strat:   # 12-05: omerfarukmerey 0.524 STRAT, public cells unchanged: snapshot before the overlay, the overlay cell with his
        # session guard + fail-closed wrapper (otherwise the k521 / k522 overlay cell, asserted below), weak-group helper and STRAT last
        assert outer in ("k521", "k522") and "drop scratch trees from /kaggle/working" in "".join(_oc[-1]["source"]), outer
        _iov = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith('"""Bounded shortlist rerankers') and "formula_consensus" in "".join(c["source"])]
        assert len(_iov) == 1, _iov
        _ovp = open(os.path.join(HERE, "pub_strat_overlay.py"), encoding="utf-8").read()
        _ovl = "print(apply_overlay('formula_consensus', Path('/kaggle/working/submission.csv'), Path(COMP), Path('/kaggle/input')))"
        _ovs = "".join(_oc[_iov[0]]["source"])
        assert _ovs.count(_ovl) == 1 and _ovp.split("import time as _ov_time", 1)[0] == _ovs.split(_ovl, 1)[0], "overlay cell differs from the 0.524 base"
        _oc[_iov[0]]["source"] = _ovp
        _oc.insert(_iov[0], code_cell(open(os.path.join(HERE, "pub_strat_snap.py"), encoding="utf-8").read()))
        _oc.insert(len(_oc) - 1, code_cell(open(os.path.join(HERE, "pub_strat_weak.py"), encoding="utf-8").read()))
        _oc.insert(len(_oc) - 1, code_cell(open(os.path.join(HERE, "pub_strat.py"), encoding="utf-8").read()))
    if mce:   # 12-05: torrreeesss v5's MultiCE cells around k522's ICE+GL cell, public code unchanged
        # 12-07: also on k521 + STRAT (MultiCE cells around the ICE+GL cell, i.e. before STRAT, which then gives the weak group its pre-overlay list)
        # 12-07: also on z527 (around its fused e160 cell = overlay + AN2 + 6-scorer ICE+GL, i.e. after the snapshot and before its STRAT)
        assert ((outer == "k522" and not strat) or (outer == "k521" and strat) or outer == "z527") and "drop scratch trees from /kaggle/working" in "".join(_oc[-1]["source"]), outer
        _ifw = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith(
            "# Cell 36: e160_0524_strat_k1_6p_h1n1" if outer == "z527" else "# ===== Forward MS/MS Isomer Fusion v2 (guarded)")]
        assert len(_ifw) == 1, _ifw
        _oc.insert(_ifw[0] + 1, code_cell(open(os.path.join(HERE, "pub_mce_bsuite.py"), encoding="utf-8").read()))
        _oc.insert(_ifw[0], code_cell(open(os.path.join(HERE, "pub_mce_expand.py"), encoding="utf-8").read()))
    if mce or outer == "t522":   # ours: the expansion leaves lists longer than 25 if the B-suite falls back; cut those rows only
        assert "drop scratch trees from /kaggle/working" in "".join(_oc[-1]["source"])
        _itr = len(_oc) - 1
        if strat or outer == "z527":   # 12-07: STRAT asserts lists <= 25 (its error would drop STRAT in the rerun), so the trim goes right before the weak-group helper
            _iwk = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith("# ===== Ours: the weak group (helper)")]
            assert len(_iwk) == 1, _iwk
            _itr = _iwk[0]
        _oc.insert(_itr, code_cell(open(os.path.join(HERE, "ours_trim25.py"), encoding="utf-8").read()))
    if sdr and outer == "z527":   # 12-07: SDR (public, unchanged; ranks 2-25 only) after the fused e160 cell (and MultiCE), right before the weak-group helper, so STRAT still restores the weak group
        _iwk = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith("# ===== Ours: the weak group (helper)")]
        assert len(_iwk) == 1, _iwk
        _oc.insert(_iwk[0], code_cell(open(os.path.join(HERE, "pub_sdr.py"), encoding="utf-8").read()))
    if mlib:   # 12-07: MergedLib (public, unchanged) right after STRAT: it acts on the weak group only, which STRAT has just given its
        # pre-overlay list, so the fused 6-scorer cell, its rank-1 lock and STRAT stay as they are for every other molecule. Its own
        # audit decides whether it acts; our call block restores submission.csv byte for byte on any error or on a change outside the weak group.
        assert outer == "z527" and "drop scratch trees from /kaggle/working" in "".join(_oc[-1]["source"]), outer
        _ist = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith("# ===== Ours (STRAT): the late stages by molecule group")]
        assert len(_ist) == 1, _ist
        _mls = open(os.path.join(HERE, "pub_mlib.py"), encoding="utf-8").read()
        _mlb = _mls.split("\n", 4)[4]   # after our 4-line credit header
        assert __import__("hashlib").sha256(_mlb.encode("utf-8")).hexdigest() == "089fb8d580f291ed516fae64a414b1b96d1d02f5c6c24ab33cf8ee35be3a3590", "not MergedLib v11"
        _mlc = ("if MERGEDLIB_ON:\n    try:\n        run_mergedlib()\n    except Exception:\n        import traceback\n        traceback.print_exc()\n"
                "        if not globals().get('IS_RERUN'):\n            raise\n        print('[mergedlib] failed in the scoring rerun: submission.csv kept', flush=True)\n")
        assert _mls.endswith("\n\n\n" + _mlc)
        _oc.insert(_ist[0] + 1, code_cell(_mls[:-len(_mlc)] + open(os.path.join(HERE, "ours_mlib_call.py"), encoding="utf-8").read()))
    if mlibs:   # 12-07, ours: strict-gate library match right after STRAT (weak group only; fail closed; audit line)
        assert outer in ("z527", "s531") and not mlib and "drop scratch trees from /kaggle/working" in "".join(_oc[-1]["source"]), (outer, mlib)
        _ist = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith("# ===== Ours (STRAT): the late stages by molecule group")]
        assert len(_ist) == 1, _ist
        if outer == "s531":   # 12-07: after sanpier's neural rank-1 swap (the last ranking cell), right before the V66AG proof cell. The swap
            # reads the post-STRAT lists once and picks its 15 ICE-blind lists by an agreed margin over the whole file; running mlibs after it
            # keeps every 0.531 row as the public notebook writes it (the swap's selection and cap are not disturbed), and on a weak-group list
            # that both touch, the library match (score >= 0.7, margin >= 0.1 over the then-current rank 1) has the last word over the
            # neural agreement (the swap itself defers to library evidence: it skips lists with library_max >= 0.825)
            _isw = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith("# ===== ours (7 Dec, real attempt from council branch C2, arm a): NEURAL RANK-1 SWAP")]
            assert len(_isw) == 1 and _isw[0] == _ist[0] + 2 and _isw[0] + 1 == len(_oc) - 2, (_isw, _ist)
            _ist = _isw
        _oc.insert(_ist[0] + 1, code_cell(open(os.path.join(HERE, "ours_mlibs.py"), encoding="utf-8").read()))
    if e1:   # 12-08, ours: E1 on s531 (public pieces byte for byte from swx7ppj v1; diagnosis mode; our gate decides)
        assert outer == "s531" and not mlibs and not cpu and "drop scratch trees from /kaggle/working" in "".join(_oc[-1]["source"]), (outer, mlibs)
        _ipin = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "MODULES['neural_scores.py'] = " in "".join(c["source"])]
        assert len(_ipin) == 1, _ipin
        _spin = "".join(_oc[_ipin[0]]["source"])
        for _old, _new in json.load(open(os.path.join(HERE, "pub_e1_neural_scores.json"), encoding="utf-8")):   # the module (adds an optional per-spectrum cache) and its pinned SHA-256
            assert _spin.count(_old) == 1, _old[:60]
            _spin = _spin.replace(_old, _new)
        _oc[_ipin[0]]["source"] = _spin
        _ist8 = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith("# \u2500\u2500 Stage machinery")]
        assert len(_ist8) == 1, _ist8
        _sst = "".join(_oc[_ist8[0]]["source"])
        for _old, _new in json.load(open(os.path.join(HERE, "pub_e1_stage.json"), encoding="utf-8")):   # swx7ppj's 3 edits of this cell (cache path for the public bundle)
            assert _sst.count(_old) == 1, _old[:60]
            _sst = _sst.replace(_old, _new)
        _oc[_ist8[0]]["source"] = _sst
        _iu8 = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith("# Upstream V66AG code cell 8, stored losslessly")]
        assert len(_iu8) == 1 and hashlib.sha256("".join(_oc[_iu8[0]]["source"]).encode("utf-8")).hexdigest().startswith("3ddbda3b"), _iu8
        _oc[_iu8[0]]["source"] = open(os.path.join(HERE, "pub_e1_cell8.py"), encoding="utf-8").read()   # outsiders (public): the same cache path
        _isw = [i for i, c in enumerate(_oc) if c["cell_type"] == "code" and "".join(c["source"]).startswith("# ===== ours (7 Dec, real attempt from council branch C2, arm a): NEURAL RANK-1 SWAP")]
        assert len(_isw) == 1 and _isw[0] + 1 == len(_oc) - 2, _isw
        _e1pub = open(os.path.join(HERE, "pub_e1_adjudicate.py"), encoding="utf-8").read()
        assert hashlib.sha256(_e1pub.encode("utf-8")).hexdigest().startswith("da531d8d1bd8"), "not E1 v1 cell 39"
        _e1z = base64.b64encode(__import__("zlib").compress(_e1pub.encode("utf-8"), 9)).decode("ascii")
        _e1g = open(os.path.join(HERE, "ours_e1_gate.py"), encoding="utf-8").read()
        assert _e1g.count("__E1_CAP__") == 1
        _e1g = _e1g.replace("__E1_CAP__", str(int(e1))).replace("_E1_PUBLIC_Z)", "_E1_PUBLIC_Z)", 1)
        _oc.insert(_isw[0] + 1, code_cell("_E1_PUBLIC_Z = '" + _e1z + "'   # swx7ppj E1 v1 cell 39, byte for byte (zlib + base64)\n" + _e1g))
        _oc.insert(_isw[0], code_cell(open(os.path.join(HERE, "ours_e1_snap.py"), encoding="utf-8").read()))
    if sp524:   # 12-07: Spectral Parallax's last cell after STRAT (reads _weak_group, the fw cell's ICE / GL interfaces, analog_cands.json, vt_lists.json)
        assert outer == "k521" and an2 and strat and "drop scratch trees from /kaggle/working" in "".join(_oc[-1]["source"]), outer
        _sps = open(os.path.join(HERE, "pub_sp524.py"), encoding="utf-8").read()
        assert __import__("hashlib").sha256(_sps.encode("utf-8")).hexdigest() == "7e87701f99561fb1e9479b682d3a7b9a027a5c8472fcfbff24d045b62cc5b6a1", "not Spectral Parallax v31 cell 41"
        _spl = "_sp524_run(ROOT, COMP)\n"
        assert _sps.endswith("\n\n" + _spl)
        _sps = _sps[:-len(_spl)] + ("try:   # ours: fail closed (its format asserts run before its own try; any error keeps submission.csv in the scoring rerun)\n"
                                    "    _sp524_run(ROOT, COMP)\nexcept Exception as _sp_e:\n    if not globals().get('IS_RERUN'):\n        raise\n"
                                    "    print('SP524 FAILED -> submission as is', repr(_sp_e), flush=True)\n")
        _oc.insert(len(_oc) - 1, code_cell(_sps))
    if dn:   # 12-07, ours: de novo insertion for the weak group, the last ranking step
        assert outer in ("k521", "k522", "z527") and "drop scratch trees from /kaggle/working" in "".join(_oc[-1]["source"]), outer
        if not strat and outer != "z527":   # the weak-group definition (omerfarukmerey's helper, unchanged); defines a function only (z527 has it)
            _oc.insert(len(_oc) - 1, code_cell(open(os.path.join(HERE, "pub_strat_weak.py"), encoding="utf-8").read()))
        _dns = open(os.path.join(HERE, "ours_dn.py"), encoding="utf-8").read()
        if outer == "z527":   # z527 has no k52x fw cell, so no _fw_left(): ours_dn would run without its session guard. Same function as k522's fw cell
            _dns = ("# ours (z527): session-time helper, the same as kozykappa k522's fw-cell _fw_left (NB_T0 from the session cell)\n"
                    "if '_fw_left' not in globals():\n    def _fw_left():\n        import time as _fwl_t\n        _t = globals().get('NB_T0')\n"
                    "        if not isinstance(_t, (int, float)):\n            return float('inf')\n        return 8.75 * 3600 - (_fwl_t.time() - float(_t)) - 300.0\n\n\n") + _dns
        _oc.insert(len(_oc) - 1, code_cell(_dns))
    _oc.insert(0, {"cell_type": "markdown", "metadata": {}, "source":
                   f"# casmi26 {name} (yasunorim)\n\nBase: " + (
                   "[LB 0.477 - Two 0.472 Fixes, Merged the Right Way]"
                   "(https://www.kaggle.com/code/busyaprime/lb-0-477-two-0-472-fixes-merged-the-right-way) by busyaprime, version 3, "
                   if outer == "p477" else
                   "[CASMI26 LB 0.480 | Neural Ensemble](https://www.kaggle.com/code/alexchilton/casmi26-lb-0-480-neural-ensemble) "
                   "by alex chilton, version 9 (bgunshui's 480 neural ensemble on the 0.479 MIDX notebook; bgunshui's longer-trained "
                   "spectrum scorer averaged with the public one), "
                   if outer == "m480" else
                   "[CASMI26 0482 Gold Apex V22](https://www.kaggle.com/code/popwenman/casmi26-0482-gold-apex-v22) by popwenman, version 2 "
                   "(romanrozen's [0.482] CASMI: From Peaks to Structures v17 with popwenman's v80 spectrum scorer; alex chilton's Gold Apex "
                   "V22, the 0.480 neural ensemble and the 0.479 MIDX notebook underneath; LOTUS candidates by qwertykeypadapple), "
                   "commit mode set to smoke by us, "
                   if outer == "g482" else
                   "[CASMI26 LB 0.488 | Peaks to Structures + Network](https://www.kaggle.com/code/alexchilton/casmi26-lb-0-488-peaks-to-structures-network) "
                   "by alex chilton, version 14 (analyticaobscura's casmi-2026: guhongbin's 0.487 on popwenman's Gold Apex V22, ozertuu's "
                   "external spectral-library rank-1 overlay, the N-1c in-test molecular network re-rank; romanrozen's v17, the 0.480 "
                   "neural ensemble and the 0.479 MIDX notebook underneath), commit mode set to smoke by us, "
                   if outer == "a488" else
                   "[CASMI26 LB[0.505]](https://www.kaggle.com/code/kozykappa/casmi26-lb-0-505) by kozykappa, version 23 (the a488 "
                   "pipeline + taeyangg4's GNPS external library and FR 3-25 fragment re-ranker, P5 tail, APRIOR adduct prior, UNIQ, NPX "
                   "natural-product likeness, E180X synthetic-library demotion; alex chilton's 0.488, romanrozen's v17 and the 0.479 MIDX "
                   "notebook underneath), commit mode set to smoke by us, "
                   if outer == "k505" else
                   "[Enveda CASMI | Stack + NPX + E180X 1.1 | LB 0.505](https://www.kaggle.com/code/goodpjw2008/enveda-casmi-stack-npx-e180x-1-1-lb-0-505) "
                   "by goodpjw2008, version 7 (kozykappa's 0.505 stack with E180X 1.1; alex chilton's 0.488, romanrozen's v17 and the "
                   "0.479 MIDX notebook underneath), commit mode set to smoke by us, "
                   if outer == "g505" else
                   "[[LB 0.511+]CASMI v80](https://www.kaggle.com/code/koushikrudra/lb-0-511-casmi-v80) by Koushik Rudra, version 1 "
                   "(kozykappa's 0.505 stack + ishankarnick's virtual natural-product tier with three neural scorers; alex chilton's "
                   "0.488, romanrozen's v17 and the 0.479 MIDX notebook underneath), commit mode set to smoke by us, "
                   if outer == "r511" else
                   "[casmi-e102-pure-0511-v80vt-kmax1-axv](https://www.kaggle.com/code/jnliang/casmi-e102-pure-0511-v80vt-kmax1-axv) by jnliang, version 2 "
                   "(Ertugrul Ozer's 0.509+ Dual-Neural & Physical Isomer notebook + ishankarnick's virtual natural-product tier, kmax 1; "
                   "romanrozen's v17, alex chilton's 0.488 and the 0.479 MIDX notebook underneath), "
                   if outer == "e102" else
                   "[Enveda CASMI26 Apex Sovereign 0520 CE Fix](https://www.kaggle.com/code/jtheyogi/enveda-casmi26-apex-sovereign-0520-ce-fix) by jtheyogi, version 1 "
                   "(the public 0.51x apex stack with its CE fix; ishankarnick's virtual natural-product tier, three neural scorers, "
                   "romanrozen's v17, alex chilton's 0.488 and the 0.479 MIDX notebook underneath), "
                   if outer == "s520" else
                   "[CASMI26 Apex 515+ SOTA VT Tier V13](https://www.kaggle.com/code/mohitnehete2005/casmi26-apex-515-sota-vt-tier-v13) by mohitnehete2005, version 4 "
                   "(the koushikrudra 0.511 stack with the VT tier; kozykappa's 0.505, alex chilton's 0.488, romanrozen's v17 and the "
                   "0.479 MIDX notebook underneath), commit mode set to smoke by us, "
                   if outer == "m515" else
                   "[casmi26 0511 combo vt](https://www.kaggle.com/code/kozykappa/casmi26-0511-combo-vt) by kozykappa, version 11 "
                   "(kozykappa's 0.505 stack + ishankarnick's virtual natural-product tier and three neural scorers; alex chilton's 0.488, "
                   "romanrozen's v17 and the 0.479 MIDX notebook underneath), "
                   if outer == "c511" else
                   "[CASMI 2026 | SOTA 0.518+ Virtual Tier Consensus](https://www.kaggle.com/code/rishabhbafnaiiitd/casmi-2026-sota-0-518-virtual-tier-consensus) "
                   "by Rishabh Bafna, version 9 (jtheyogi's Apex Sovereign 0520 CE Fix with ExtLib2 on; ishankarnick's virtual natural-product "
                   "tier, three neural scorers, romanrozen's v17, alex chilton's 0.488 and the 0.479 MIDX notebook underneath), "
                   if outer == "v518" else
                   "[CASMI26 LB 0.512 | Parent-Spectrum Evidence](https://www.kaggle.com/code/ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence) "
                   "by ishankarnick, version 3 (his virtual natural-product tier with parent-spectrum evidence on the Dual-Neural v1 + v80 "
                   "stack; kozykappa's 0.505, alex chilton's 0.488, romanrozen's v17 and the 0.479 MIDX notebook underneath), "
                   if outer == "i512" else
                   "[Enveda CASMI26 Apex v2450 Linked Analogues 0523](https://www.kaggle.com/code/jtheyogi/enveda-casmi26-apex-v2450-linked-analogues-0523) "
                   "by jtheyogi, version 1 (rajrajak99's Apex v2450 adduct-gated virtual NPs: APRIOR adduct evidence sets the virtual tier's "
                   "rank-1 margin; mathleteutd's linked-neighbour analogues at rank 3; junlaii's v35 dual-neural pipeline, ishankarnick's "
                   "virtual natural-product tier, kozykappa's 0.505, alex chilton's 0.488, romanrozen's v17 and the 0.479 MIDX notebook "
                   "underneath), commit mode set to smoke by us, "
                   if outer == "j523" else
                   "[Enveda CASMI26 Apex Grand Ensemble 0525](https://www.kaggle.com/code/jtheyogi/enveda-casmi26-apex-grand-ensemble-0525) "
                   "by jtheyogi, version 1 (his 0523 notebook with the APRIOR adduct evidence added to every virtual-tier comparison instead of "
                   "gating the rank-1 margin, and ishankarnick's parent-spectrum evidence as a virtual-tier arm; rajrajak99's Apex v2450, "
                   "mathleteutd's linked-neighbour analogues, junlaii's v35 dual-neural pipeline, ishankarnick's virtual natural-product tier, "
                   "kozykappa's 0.505, alex chilton's 0.488, romanrozen's v17 and the 0.479 MIDX notebook underneath), commit mode set to smoke by us, "
                   if outer == "g525" else
                   "[casmi26 exp355 0511 icegl only](https://www.kaggle.com/code/adityaraj0612/casmi26-exp355-0511-icegl-only) by adityaraj0612, "
                   "version 1, LB 0.514 (koushikrudra's 0.511 v80 stack with the natural-product family prior, and a forward MS/MS isomer "
                   "fusion cell: ICEBERG 2.1 + GLACIER re-rank of the same-formula isomer groups inside the final top 25; ishankarnick's "
                   "virtual natural-product tier, kozykappa's 0.505, alex chilton's 0.488, romanrozen's v17 and the 0.479 MIDX notebook "
                   "underneath), commit mode set to smoke by us, "
                   if outer == "x355" else
                   "[CASMI26 0.514 exp355 ICE+GL Guarded H1N1](https://www.kaggle.com/code/kozykappa/casmi26-0-514-exp355-ice-gl-guarded-h1n1) "
                   "by kozykappa, version 12 (adityaraj0612's exp355, LB 0.514, with its forward-model cell hardened: GLACIER on real [M+H]+ "
                   "spectra with [M+NH4]+ / [M-H2O+H]+ proxies, session guard, fail-closed write; koushikrudra's 0.511 v80 stack with the "
                   "natural-product family prior, ishankarnick's virtual natural-product tier, kozykappa's 0.505, alex chilton's 0.488, "
                   "romanrozen's v17 and the 0.479 MIDX notebook underneath), commit mode set to smoke by us, "
                   if outer == "k514" else
                   "[CASMI26 LB[0.521] Isomer Fusion AS355](https://www.kaggle.com/code/kozykappa/casmi26-lb-0-521-isomer-fusion-as355) "
                   "by kozykappa, version 2 (José Pedro Solano's V66AG V1, LB 0.517, as reproduced by dennis6886, with dennis6886's bounded "
                   "shortlist reranker in formula_consensus mode and kozykappa's guarded ICE+GL forward-model cell with the exp355 GLACIER "
                   "input (AS355); ozertuu's dual-neural stack, ishankarnick's virtual natural-product tier with parent-spectrum evidence, "
                   "koushikrudra's v80 stack and the 0.479 MIDX notebook underneath; its packed upstream cells 5, 6 and 12 unpacked by us, "
                   "byte for byte, so our build can reach the frozen pipeline), "
                   if outer == "k521" else
                   "[CASMI26 0.522 Isomer Fusion AS355 \u03bb0.65](https://www.kaggle.com/code/kozykappa/casmi26-0-522-isomer-fusion-as355-0-65) "
                   "by kozykappa, version 21 (his LB[0.521] Isomer Fusion AS355 with jiyuhao1213's rank-1 lock on the ICE+GL fusion (casmi26-v214, "
                   "FUSE_KEEP1: the fusion re-orders ranks 2-25 only), fusion weights 0.65 and the VT x analog agreement bonus also for the "
                   "pipeline's own answers (AGREE_TOWER); José Pedro Solano's V66AG V1 as reproduced by dennis6886, dennis6886's bounded "
                   "shortlist reranker in formula_consensus mode, kozykappa's guarded ICE+GL cell, ozertuu's dual-neural stack, ishankarnick's "
                   "virtual natural-product tier with parent-spectrum evidence, koushikrudra's v80 stack and the 0.479 MIDX notebook underneath; "
                   "its packed upstream cells 5, 6 and 12 unpacked by us, byte for byte, so our build can reach the frozen pipeline), "
                   if outer == "k522" else
                   "[casmi26-0522-multice-fusion.](https://www.kaggle.com/code/torrreeesss/casmi26-0522-multice-fusion) by torrreeesss, "
                   "version 5 (also run as mgoto51004's Enveda CASMI26 E014 Frontier 0.522 fork: the 0.511 dual-neural pipeline with ozertuu's "
                   "analog channel, ishankarnick's virtual natural-product tier, the VT x analog agreement, dennis6886's formula_consensus "
                   "overlay, a Stage-1 expansion from easonyanyan's MultiCE V2 natural-product index before kozykappa's guarded ICE+GL cell, "
                   "and the MultiCE / negative-mode forward-model B-suite after it; romanrozen's v17, alex chilton's 0.488 and the 0.479 MIDX "
                   "notebook underneath), "
                   if outer == "t522" else
                   "[CASMI26 LB[0.527] 6-Scorer Fusion + Analog N12](https://www.kaggle.com/code/kozykappa/casmi26-lb-0-527-6-scorer-fusion-analog-n12) "
                   "by kozykappa, version 36 (jnliang's [casmi-e160-0524-strat-keep1-6p-h1n1](https://www.kaggle.com/code/jnliang/casmi-e160-0524-strat-keep1-6p-h1n1), "
                   "LB 0.526, with the analog channel's TOP_NEIGHBOURS 8 -> 12 from yunlong's casmi26-v111-v524-nb12: omerfarukmerey's 0.524 STRAT, "
                   "the formula-consensus overlay and koushikrudra's AN2 rank-2 insert, and a rank-1-locked same-formula isomer fusion of six "
                   "scorers (ICEBERG and GLACIER H1N1 by ahmedberatozer / kozykappa, jnliang's V10 / V9 forward-fragmentation, V7 CrossPhys and V11 "
                   "IsomerCross models); José Pedro Solano's V66AG V1 as reproduced by dennis6886, ozertuu's dual-neural stack, ishankarnick's "
                   "virtual natural-product tier, koushikrudra's v80 stack and the 0.479 MIDX notebook underneath; its packed upstream cells 5, 6 "
                   "and 12 unpacked by us, byte for byte, so our build can reach the frozen pipeline), "
                   if outer == "z527" else
                   "[CASMI26 LB 0.531 | Neural Rank-1 Swap](https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap) "
                   "by Saner Turhaner (sanpier), version 2 (kozykappa's [CASMI26 LB[0.527] 6-Scorer Fusion + Analog N12](https://www.kaggle.com/code/kozykappa/casmi26-lb-0-527-6-scorer-fusion-analog-n12) "
                   "= jnliang's [casmi-e160-0524-strat-keep1-6p-h1n1](https://www.kaggle.com/code/jnliang/casmi-e160-0524-strat-keep1-6p-h1n1) with yunlong's "
                   "TOP_NEIGHBOURS 12, plus one line in the fused e160 cell that exports its member scores and a last cell, the neural rank-1 swap: on "
                   "lists that ICEBERG and GLACIER did not score, a same-formula candidate that jnliang's V10 / V9 / V7 CrossPhys / V11 scorers all rank "
                   "above the leader takes rank 1 on the 15 lists with the largest agreed margin; omerfarukmerey's 0.524 STRAT, the formula-consensus "
                   "overlay, koushikrudra's AN2, the rank-1-locked six-scorer isomer fusion (ICEBERG and GLACIER H1N1 by ahmedberatozer / kozykappa), "
                   "José Pedro Solano's V66AG V1 as reproduced by dennis6886, ozertuu's dual-neural stack, ishankarnick's virtual natural-product tier, "
                   "koushikrudra's v80 stack and the 0.479 MIDX notebook underneath; its packed upstream cells 5, 6 and 12 unpacked by us, byte for byte, "
                   "so our build can reach the frozen pipeline), "
                   if outer == "s531" else
                   "[CASMI26 LB 0.520 | v66ag + NLC + Overlay + ICE+GL](https://www.kaggle.com/code/kozykappa/casmi26-lb-0-520-v66ag-nlc-overlay-ice-gl) "
                   "by kozykappa, version 1 (José Pedro Solano's V66AG V1, LB 0.517, as reproduced by dennis6886, with adityaraj0612's NLC, "
                   "dennis6886's bounded shortlist reranker in formula_consensus mode" + (" [removed by us in this version: fc pair control]" if fcoff else "") +
                   " and kozykappa's guarded ICE+GL forward-model cell; ozertuu's dual-neural stack, ishankarnick's virtual natural-product tier, "
                   "koushikrudra's v80 stack and the 0.479 MIDX notebook underneath; its packed upstream cells 5, 6 and 12 unpacked by us, "
                   "byte for byte, so our build can reach the frozen pipeline). The ICEBERG and GLACIER packages "
                   "(ahmedberatozer/casmi26-iceberg, ahmedberatozer/casmi26-glacier) are attached by us (12-04: the public version finds "
                   "the same packages in dmitriigluzdov's attributed-v4g assets, so its ICE+GL cell runs there too), "
                   if outer == "k520" else
                   "[CASMI26 Parent Spectrum Reranking](https://www.kaggle.com/code/dennis6886/casmi26-parent-spectrum-reranking) by dennis6886, "
                   "version 7 (adityaraj0612's exp356, LB 0.514: exp355 with NLC neutral-loss consistency and NPX 0.38, plus a "
                   "corroborated-challenger shortlist reranker; koushikrudra's 0.511 v80 stack, ishankarnick's virtual natural-product tier, "
                   "kozykappa's 0.505, alex chilton's 0.488, romanrozen's v17 and the 0.479 MIDX notebook underneath; its campaign-proof "
                   "cell removed), commit mode set to smoke by us, "
                   if outer == "d356" else
                   "[CASMI26 LB 0.479 | MIDX Exact Dedup Fill](https://www.kaggle.com/code/alexchilton/casmi26-lb-0-479-midx-exact-dedup-fill) "
                   "by alex chilton, version 8 (Baidalin Adilzhan's casmi26 midx exact dedup fill, run verbatim; built on Kunal Desale's MID "
                   "notebook and busyaprime's merge), ") + "and everything it credits (its cells below, unchanged). Ours: inside its embedded frozen pipeline (same as the f465 "
                   "base we used before), our own COCONUT table in engine 2's pool and our learned fragment credits (lfrag); "
                   + ("after its final merge, our PubChem mid-slot insertion. " if pcins else "")
                   + (f"In engine 1, our class-1 ranker re-deals the slots of the candidates with library spectra (c1r={c1r}). " if c1r > 0 else "")
                   + ("Public cell added after the final merge: kozykappa's CONGENER (one biosynthetic step from a spectrally linked test "
                      "neighbour, ranks 2-3 only), as published in [Enveda CASMI26 Apex Sovereign Congener 0522]"
                      "(https://www.kaggle.com/code/jtheyogi/enveda-casmi26-apex-sovereign-congener-0522) by jtheyogi, version 1, unchanged. " if cg else "")
                   + ("Public cell added after the final merge: mathleteutd's linked-neighbour analogues (single edits of a confident "
                      "spectrally linked test neighbour's answer, mass-matched, rank 3 only), as published in [CASMI26 | Dual-neural stack + "
                      "linked-neighbour analogues](https://www.kaggle.com/code/mathleteutd/casmi26-dual-neural-stack-neighbour-analogues) "
                      "by mathleteutd, version 4, unchanged. " if nbr else "")
                   + ("Public cell added as the last ranking step: forward MS/MS isomer fusion v2 (ICEBERG 2.1 + GLACIER re-rank of the "
                      "same-formula isomer groups inside the final top 25; adityaraj0612's exp355 cell hardened by kozykappa), as published in "
                      "[CASMI26 0.514 exp355 ICE+GL Guarded H1N1](https://www.kaggle.com/code/kozykappa/casmi26-0-514-exp355-ice-gl-guarded-h1n1) "
                      "by kozykappa, version 12, unchanged. " if fw else "")
                   + ("Public cell added before the isomer fusion: the bounded shortlist reranker in formula_consensus mode (mass, top-10 "
                      "formula consensus and documentation; a rank 2-4 challenger may take rank 1), by dennis6886, in the order of "
                      "[CASMI26 0516(e) Overlay then ICE+GL Isomer Fusion](https://www.kaggle.com/code/kozykappa/casmi26-0516-e-overlay-then-ice-gl-isomer-fusion) "
                      "by kozykappa, unchanged except the mode line and our fail-closed wrapper. " if fc else "")
                   + ("Public cell added after it: the corroborated-challenger shortlist reranker (a same-formula rank-2/3 challenger takes rank 1 "
                      "only when citation and natural-origin evidence corroborate it), as published in [CASMI26 Parent Spectrum Reranking]"
                      "(https://www.kaggle.com/code/dennis6886/casmi26-parent-spectrum-reranking) by dennis6886, version 7, unchanged. " if cc else "")
                   + ("Ours: the virtual tier cell is replaced by the one in [CASMI26 LB 0.512 | Parent-Spectrum Evidence]"
                      "(https://www.kaggle.com/code/ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence) by ishankarnick, version 3, unchanged "
                      "(the same tier code plus his parent-spectrum evidence and his casmi26-vtpid table). " if ps else "")
                   + ("Ours, right after the virtual tier cell: a VT candidate that is also a one-step edit of a library structure whose "
                      "spectra match the query (our analog index from train.parquet, 10 test adducts) gets a bonus from our LightGBM "
                      "(fitted on held-out simulated molecules); it re-orders the tier's candidates only, the comparison with the "
                      "pipeline's answers keeps the tier's own score, and only molecules with a weak own library match are touched. " if agree else "")
                   + ("Public parts (12-04) before the ICE+GL cell: the ANALOG RANK-2 INSERT and its version of the analog cell (which also "
                      "dumps the top-5 analog SMILES), as published in [[LB 0.521++] CASMI+ Overlay + GLI](https://www.kaggle.com/code/koushikrudra/lb-0-521-casmi-overlay-gli) "
                      "by koushikrudra, version 1, unchanged. " if an2 else "")
                   + ("Public parts (12-04): Analog Candidate Rescue (a mass-checked novel analog at rank 4 before the ICE+GL cell) with its "
                      "version of the analog cell and its report cell, as published in [CASMI26 - 0.521 baseline + Analog Candidate Rescue]"
                      "(https://www.kaggle.com/code/torrreeesss/casmi26-0-521-baseline-analog-candidate-rescue) by torrreeesss, version 1, "
                      "unchanged apart from our fail-closed wrapper. " if acr else "")
                   + ("Public cell after the " + ("fused e160 cell (before the weak-group helper, so STRAT still restores the weak group)" if outer == "z527" else "ICE+GL cell") + ": SDR, scorer-disagreement reranking of ranks 2-25 (public and own neural scorer "
                      "agreement, max shift 3), as published in [casmi26 exp420 0521 an2 dualfp sdr](https://www.kaggle.com/code/coder057/casmi26-exp420-0521-an2-dualfp-sdr) "
                      "(adityaraj0612's exp series), version 1, unchanged. " if sdr else "")
                   + ("Public part inside the ICE+GL cell: dualfp, attention rescoring of the fused top 25 by ICEBERG / GLACIER agreement over "
                      "Morgan + MACCS similarity (the cell then equals cell 37 of [casmi26 exp420 0521 an2 dualfp sdr](https://www.kaggle.com/code/coder057/casmi26-exp420-0521-an2-dualfp-sdr) "
                      "by coder057, version 1, unchanged). " if dualfp else "")
                   + ("Public cell added before the virtual tier: NLC, neutral-loss consistency of labile bonds (glycosides, esters, "
                      "sulfates, phosphates) re-ordering ranks 2-25 only, as published in [casmi26 exp356 0511 npx038 nlc icegl]"
                      "(https://www.kaggle.com/code/adityaraj0612/casmi26-exp356-0511-npx038-nlc-icegl) by adityaraj0612, unchanged. " if nlc else "")
                   + ("Public part STRAT (12-05): a snapshot of the lists before the formula-consensus overlay, the overlay cell with a session "
                      "guard and fail-closed wrapper, and at the end the weak group (ishankarnick's 'restpos' stratum: no library match >= 0.825, "
                      "the external library left rank 1 alone, positive mode only) gets its snapshot list back, as published in "
                      "[CASMI26 LB 0.524 | Rerank only where it helps](https://www.kaggle.com/code/omerfarukmerey/casmi26-lb-0-524-rerank-only-where-it-helps) "
                      "by omerfarukmerey, version 2, unchanged. " if strat else "")
                   + ("Public parts (12-05) around the " + ("fused e160 cell (after the snapshot, before STRAT)" if outer == "z527" else "ICE+GL cell") + ": the Stage-1 expansion from easonyanyan's MultiCE V2 natural-product index "
                      "(up to 15 structures after rank 25) before it, and the B-suite (MultiCE V2 + negative-mode forward model rerank of ranks "
                      "2-40, a guarded leader change, InChIKey-14 dedup, cut to 25) after it, as published in [casmi26-0522-multice-fusion.]"
                      "(https://www.kaggle.com/code/torrreeesss/casmi26-0522-multice-fusion) by torrreeesss, version 5, unchanged "
                      "(models: [CASMI26 V50 MultiCE Rank1 Rescue](https://www.kaggle.com/code/easonyanyan/casmi26-v50-multice-rank1-rescue) by easonyanyan). " if mce else "")
                   + ("Ours (12-06): the MultiCE checkpoint `multice_v2.pt` is not in that kernel's output, so the public cells fall back; this version attaches the public retraining "
                      "[casmi26-train-multice](https://www.kaggle.com/code/yulongpeng1/casmi26-train-multice) by yulongpeng1 so that the B-suite rescoring actually runs (the Stage-1 expansion still falls back: no NP index). " if mce and mcey else "")
                   + ("Ours: a last check cuts any list longer than 25 (only if the B-suite fell back). " if (mce or outer == "t522") and not (strat or outer == "z527") else "")
                   + ("Ours: a check cuts any list longer than 25 (only if the B-suite fell back), placed before STRAT so that STRAT's own format check holds. " if mce and (strat or outer == "z527") else "")
                   + ("Public cell after STRAT (12-07): the Spectral Parallax step (weak-group molecules only: a challenger proposed by the analog "
                      "channel and the virtual tier, verified by ICEBERG + GLACIER against same-formula references, goes to ranks 2-5; rank 1 never "
                      "changes), as published in [CASMI 2026 | Spectral Parallax](https://www.kaggle.com/code/romantamrazov/casmi-2026-spectral-parallax) "
                      "by romantamrazov, version 31 (the same cell in [0.524+ CASMI26 Dual-Neural & Physical Isomer](https://www.kaggle.com/code/ozertuu/0-524-casmi26-dual-neural-physical-isomer) "
                      "by ozertuu, version 226), unchanged apart from our fail-closed wrapper on its call. " if sp524 else "")
                   + ("Public cell right after STRAT (12-07): MergedLib, a library search of the competition's train.parquet for weak-group "
                      "molecules only (fragment + neutral-loss cosine, single-spectrum or collision-energy-merged library spectra, whichever wins its "
                      "own check on the held-out enveda-np-examples; that check also sets the thresholds for a rank-1 promotion or a rank-2 insert), "
                      "as published in [CASMI26 | Skip Weak Sims, Guard the Leader](https://www.kaggle.com/code/rishabhbafnaiiitd/casmi26-skip-weak-sims-guard-the-leader) "
                      "by Rishabh Bafna, version 11, unchanged apart from our call block (fail closed, audit line, no change outside the weak group). " if mlib else "")
                   + ("Ours, " + ("after the neural rank-1 swap (the last ranking cell)" if outer == "s531" else "right after STRAT") + " (12-07): a strict-gate library match for weak-group molecules only, our own re-implementation of the "
                      "idea of MergedLib in [CASMI26 | Skip Weak Sims, Guard the Leader](https://www.kaggle.com/code/rishabhbafnaiiitd/casmi26-skip-weak-sims-guard-the-leader) "
                      "by Rishabh Bafna, version 11 (fragment + neutral-loss cosine against the competition's train.parquet spectra). A library structure "
                      "goes to rank 1 only when its score is >= 0.7 with >= 6 matched fragments, it beats the runner-up library structure by 0.2 and the "
                      "current rank 1 by 0.1, and >= 2 of its library spectra agree; no rank-2 insert; any error or change outside the weak group keeps submission.csv. " if mlibs else "")
                   + ("Ours, last ranking step (12-07): de novo candidate insertion built on [casmi26 522 dn insert](https://www.kaggle.com/code/aideesis/casmi26-522-dn-insert) "
                      "by aideesis, version 2, with its model and helpers (dataset [casmi26 dn model v1](https://www.kaggle.com/datasets/aideesis/casmi26-dn-model-v1) by aideesis). "
                      "Our changes: weak-group molecules only (and only their spectra decoded), formula check at 5 ppm, the checkpoint read with "
                      "weights_only=True only (otherwise the part is skipped), a time budget, a fixed sampling seed, rank 1 never changes. "
                      + ("The weak-group definition is omerfarukmerey's helper cell from the 0.524 notebook, unchanged. " if not strat and outer != "z527" else "")
                      + ("A session-time helper (the same function as in kozykappa's 0.522 fw cell) gives it its time guard. " if outer == "z527" else "") if dn else "") + "\n"})
    for c in _oc:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    nb = _outer
json.dump(nb, open(os.path.join(HERE, "main.ipynb"), "w", encoding="utf-8"), indent=None, separators=(",", ":"))   # compact (11-07: SaveKernel rejected a 1.6 MB notebook)

meta = {"id": f"yasunorim/casmi26-e3{name}", "title": f"casmi26 e3{name}", "code_file": "main.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true",
        "enable_tpu": "false", "machine_shape": "NvidiaTeslaT4", "enable_internet": "false",
        # the base notebook's own image (Python 3.12; its preflight asserts 3.12 and a T4)
        "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
        "dataset_sources": ["prvsiyan/casmi26-ranker-features", "prvsiyan/casmi26-fp-models-v2",
                            "dmitriigluzdov/casmi26-pubchem-popularity-prior", "megayak/casmi26-simulated-ranker-rows",
                            "ahmedberatozer/casmi26-fpnet-full1", "ahmedberatozer/casmi26-glacier",
                            "ahmedberatozer/casmi26-iceberg", "ahmedberatozer/casmi26-pubchem-tier",
                            "ahmedberatozer/casmi26-v2-pool", "ahmedberatozer/casmi26-v3-models",
                            "ahmedberatozer/casmi26-v4b-models",
                            "prvsiyan/chebi-lipidmaps-casmi26" if base == "e006" else "sergiomalv/casmi-chebi-lmsd-structures",
                            "prvsiyan/coconut-casmi26-candidates"] + (["yasunorim/casmi26-own-coconut-candidates"] if ownco else []) + (["yasunorim/casmi26-own-pubchem-tier"] if ownpc or ownpcnp > 0 else [])
                           + (["franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints", "metric/rdkit-2026-3-3-wheel"] if base in ("v15", "v22") else
                              ["hengck23/hengck23-dreams-enveda-casmi26", "metric/rdkit-2026-3-3-wheel", "eveliaveldrine/rdkit-wheels"]),
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "kernel_sources": ["yasunorim/casmi26-fp2-peak-transformer", "yasunorim/casmi26-fp2L3"] + (["ahmedberatozer/casmi26-bioext-build"] if bx else []) + ([dnsrc] if denovo > 0 and not pcl else []),
        "model_sources": []}
if base == "f465":   # dmitriigluzdov's five datasets are self-contained; no other inputs (find() takes the shortest glob hit)
    meta["dataset_sources"] = ["dmitriigluzdov/casmi26-fold-safe-fpnet", "dmitriigluzdov/casmi26-natural-product-knowledge-table",
                               "dmitriigluzdov/casmi26-natural-product-panel-benchmark", "dmitriigluzdov/casmi26-pubchem-popularity-prior",
                               "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"] + (
        ["yasunorim/casmi26-own-coconut-candidates"] if ownco else []) + (["yasunorim/casmi26-own-pubchem-tier"] if ownpc or ownpcnp > 0 else []) + (["sanpier/casmi-spectrum-model-v1"] if nnw > 0 else [])
    meta["kernel_sources"] = ["yasunorim/casmi26-e3rk0"] if rknew > 0 or c1r > 0 else []
if base == "p477":   # busyaprime's inputs and image, + our own COCONUT table
    meta["dataset_sources"] = ["sanpier/casmi-spectrum-model-v1", "dmitriigluzdov/casmi26-fold-safe-fpnet",
                               "dmitriigluzdov/casmi26-natural-product-knowledge-table", "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
                               "dmitriigluzdov/casmi26-pubchem-popularity-prior", "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
                               "sanpier/catalogue-experiment-saner"] + (["yasunorim/casmi26-own-coconut-candidates"] if ownco else [])
    meta["kernel_sources"] = ["yasunorim/casmi26-e3rk0"] if c1r > 0 else []
    meta["docker_image"] = "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435"
    if outer in ("m479", "m480", "g482", "a488", "k505", "g505", "r511", "e102", "s520", "m515", "c511", "v518", "i512", "j523", "g525", "x355", "k514", "d356", "k520", "k521", "k522", "t522", "z527", "s531"):   # alexchilton v8/v9's image and its extra RDKit wheel (the runs that scored 0.479 / 0.480)
        meta["dataset_sources"].append("metric/rdkit-2026-3-3-wheel")
        if outer == "m480":   # alexchilton "LB 0.480 | Neural Ensemble" v9: bgunshui's longer-trained spectrum scorer (kernel output)
            meta["kernel_sources"] = meta["kernel_sources"] + ["bgunshui/casmi26-scorer-train-public"]
        meta["docker_image"] = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
        if outer == "g482":   # popwenman v22's inputs and image: his v80 scorer (kernel output) and the LOTUS candidates
            meta["kernel_sources"] = [k for k in meta["kernel_sources"] if k != "bgunshui/casmi26-scorer-train-public"] + ["popwenman/casmi26-scorer-train-v80"]
            meta["dataset_sources"].append("qwertykeypadapple/casmi26-lotus-candidates")
            meta["docker_image"] = "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01"
        if outer == "a488":   # alexchilton v14's inputs and image (37c64f7d): v80 scorer, ozertuu's two external libraries
            meta["kernel_sources"] = [k for k in meta["kernel_sources"] if k != "bgunshui/casmi26-scorer-train-public"] + ["popwenman/casmi26-scorer-train-v80"]
            meta["dataset_sources"] += ["samartalwar/casmi-2026-spectral-library-massbankharmonized", "takumuhata/casmi26-extlib"]
        if outer in ("r511", "e102", "s520", "m515", "c511", "v518", "i512", "j523", "g525", "x355", "k514", "d356", "k520", "k521", "k522", "t522", "z527", "s531"):   # koushikrudra v1's inputs and image (e102: the same 15 datasets + v80 kernel, its own image below): k505's + bgunshui v2 scorer, ishankarnick x1full scorer, VT tier
            meta["kernel_sources"] = [k for k in meta["kernel_sources"] if k != "bgunshui/casmi26-scorer-train-public"] + ["popwenman/casmi26-scorer-train-v80"]
            meta["dataset_sources"] += ["samartalwar/casmi-2026-spectral-library-massbankharmonized", "taeyangg4/casmi26-extlib-gnps-full",
                                        "taeyangg4/casmi26-fr3to25-clean", "bgunshui/casmi26-scorer-v2-model", "ishankarnick/casmi-scorer-x1full",
                                        "ishankarnick/casmi26-vt0", "ishankarnick/casmi26-vtlp"]
            meta["docker_image"] = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
            if outer == "c511":   # kozykappa v11's own image
                meta["docker_image"] = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
            if outer == "v518":   # rishabhbafnaiiitd v9 lists these (ExtLib2, prvsiyan's scorer seeds, LOTUS candidates, ozertuu linalg cache)
                meta["dataset_sources"] += ["nakhun/casmi26-extlib2", "prvsiyan/casmi26-self-trained-scorer-seeds",
                                            "qwertykeypadapple/casmi26-lotus-candidates", "ozertuu/quantum-sim-linalg-cache"]
            if outer in ("j523", "g525"):   # jtheyogi v1 lists these besides r511's (godgod3's v80 copy, ExtLib, ExtLib2, v3 models, NP tables)
                meta["dataset_sources"] += ["godgod3/casmi26-scorer-train-v80-1", "takumuhata/casmi26-extlib", "nakhun/casmi26-extlib2",
                                            "ahmedberatozer/casmi26-v3-models", "sanpier/casmi-spectrum-model-v1", "dmitriigluzdov/casmi26-fold-safe-fpnet",
                                            "dmitriigluzdov/casmi26-natural-product-knowledge-table", "dmitriigluzdov/casmi26-natural-product-panel-benchmark"]
            if outer in ("z527", "s531"):   # (s531: sanpier 0.531 v2 lists the same 23 datasets) kozykappa 0.527 v36 (= jnliang e160) also lists jnliang's four forward-fragmentation scorers + shared kit (the 6-scorer fusion)
                meta["dataset_sources"] += ["jnliang/casmi26-scorer-v10-fwdfrag", "jnliang/casmi26-scorer-v11-isomercross", "jnliang/casmi26-scorer-v7-crossphys",
                                            "jnliang/casmi26-scorer-v7-xinst", "jnliang/casmi26-scorer-v9-fwdfrag"]
            if outer in ("x355", "k514", "d356", "k520", "t522", "z527", "s531"):   # (t522: torrreeesss v5 lists them too) adityaraj0612 exp355 also lists the ICEBERG and GLACIER packages (its forward-model cell); k520 (ours, 12-03): attached; 12-04: unneeded, the public run finds the same packages in dmitriigluzdov attributed-v4g assets (k521 keeps the public list)
                meta["dataset_sources"] += ["ahmedberatozer/casmi26-glacier", "ahmedberatozer/casmi26-iceberg"]
            if outer in ("i512", "g525", "k520", "k521", "k522", "t522", "z527", "s531") or ps:   # ishankarnick v3 (and jtheyogi 0525, kozykappa 0.520) also list his parent-spectrum table
                meta["dataset_sources"] += ["ishankarnick/casmi26-vtpid"]
            if outer in ("k520", "k521", "k522", "t522", "z527", "s531"):   # kozykappa 0.520 v1 (and 0.521 AS355 v2, 0.522 v21; torrreeesss v5) also list these (sanpier's spectrum model, dmitriigluzdov's tables are already in the base list)
                meta["dataset_sources"] += ["sanpier/casmi-spectrum-model-v1", "dmitriigluzdov/casmi26-fold-safe-fpnet"]
            if mce:   # torrreeesss v5's MultiCE models (kernel output)
                meta["kernel_sources"] = meta["kernel_sources"] + ["easonyanyan/casmi26-v50-multice-rank1-rescue"]
            if mcey:   # 12-06: that kernel's output holds no multice_v2.pt (never published; the public cells fall back). yulongpeng1's public retraining does
                meta["kernel_sources"] = meta["kernel_sources"] + ["yulongpeng1/casmi26-train-multice"]
            if drl:   # 12-08: DreaMS checkpoint, align adapter, pool table / masses (CC BY 4.0) and the pool vectors (train-inputs; mol_vectors.npy + ids)
                meta["dataset_sources"] += ["n10705013/casmi26-align-weights-1011", "n10705013/casmi26-align-train-inputs-1014"]
            if dn:   # 12-07: aideesis's de novo model and helpers (dnv1_best.pt, bpe.json, model_defs.py, merge_lib.py)
                meta["dataset_sources"] += ["aideesis/casmi26-dn-model-v1"]
            if outer == "t522":   # torrreeesss v5 also lists ozertuu's analog channel and easonyanyan's MultiCE V2 kernel output (multice_v2.pt, neg_fwd_v2.pt, np index)
                meta["dataset_sources"] += ["ozertuu/casmi26-analog-channel"]
                meta["kernel_sources"] = meta["kernel_sources"] + ["easonyanyan/casmi26-v50-multice-rank1-rescue"]
            if outer == "s520":   # jtheyogi v1 also lists these (ahmedberatozer v4b models, LOTUS candidates, ozertuu linalg cache)
                meta["dataset_sources"] += ["ahmedberatozer/casmi26-v4b-models", "qwertykeypadapple/casmi26-lotus-candidates", "ozertuu/quantum-sim-linalg-cache"]
            # e102 keeps r511's GPU image: jnliang v2's listed image (gcr.io/kaggle-images 7de5e149) is the CPU image, and
            # e3e102-1 (11-29) stopped in the frozen pipeline's T4 preflight (nvidia-smi exit 12)
        if outer in ("k505", "g505"):   # kozykappa v23 / goodpjw2008 v7 inputs (same 37c64f7d image): v80 scorer, MassBank, taeyangg4's GNPS extlib + FR 3-25
            meta["kernel_sources"] = [k for k in meta["kernel_sources"] if k != "bgunshui/casmi26-scorer-train-public"] + ["popwenman/casmi26-scorer-train-v80"]
            meta["dataset_sources"] += ["samartalwar/casmi-2026-spectral-library-massbankharmonized", "taeyangg4/casmi26-extlib-gnps-full",
                                        "taeyangg4/casmi26-fr3to25-clean"]
if cpu:
    meta.update(enable_gpu="false")
    meta.pop("machine_shape")
if icew:
    meta["dataset_sources"].append(icew)
json.dump(meta, open(os.path.join(HERE, "kernel-metadata.json"), "w"), indent=2)
print("wrote main.ipynb", meta["id"], "denovo", denovo, "dns", dns, "dnmin", dnmin, "dnforms", dnforms, "dnlib", dnlib,
      "dnsrc", dnsrc if denovo > 0 else "-", "mmp", mmp, "fgap", fgap, "fgapk", fgapk, "nl", nl, nlcov, "nlion", nlion, "base", base, "bfrag", bfrag, "lfrag", lfrag, "fins", fins, "pcfix", pcfix, "pcvote", pcvote, "latecut", latecut, "pcguard", pcguard, "pclcap", pclcap, "bx", bx, "n1neg", n1neg, "bt", bt, "ownpcnp", ownpcnp, "ownco", ownco, "outer", outer, "cg", cg, "nbr", nbr, "nlc", nlc, "fw", fw, "cc", cc, "fc", fc, "agree", agree, "agw", agw, "ps", ps, "an2", an2, "acr", acr, "sdr", sdr, "dualfp", dualfp, "strat", strat, "mce", mce, "sp524", sp524, "dn", dn, "mlib", mlib, "mlibs", mlibs, "onp", onp, "ae", ae, "aetau", aetau, "aenmax", aenmax, "aev", aev, "aep", aep, "aer1", aer1, "aer1lib", aer1lib, "arb", arb, "c1r", c1r, "icepar", icepar, "icew", icew or "-", "n1b", n1b, "ownpc", ownpc, "dnnoinj", dnnoinj, "dnslot", dnslot, "val", val, "fp2gap", fp2gap, "nn", nnw, "fpe", fpe, "ebe", ebe, "cpu", cpu)
