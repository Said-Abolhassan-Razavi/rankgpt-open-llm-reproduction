# Demo queries (BM25 top-5 vs cross-encoder top-5 vs RankZephyr top-5)

★ = relevant in the qrels. Candidates: course-testbed BM25 (title + abstract, 200 words). RankZephyr-7B 4-bit, sliding window 20/10; the raw output shown is the final (top) window.


## scifact — query 1278 (largest gain over both BM25 and the cross-encoder)

**Query:** The treatment of cancer patients with co-IR blockade does not cause any adverse autoimmune events.

nDCG@10: BM25 28.9 · cross-encoder 28.9 · RankZephyr 100.0

| rank | BM25 | cross-encoder | RankZephyr |
|---|---|---|---|
| 1 | · In vitro characterization of the anti-PD-1 antibody nivolumab, BMS-936… | · In vitro characterization of the anti-PD-1 antibody nivolumab, BMS-936… | ★ Is autoimmunity the Achilles' heel of cancer immunotherapy? |
| 2 | · Key questions about the checkpoint blockade-are microRNAs an answer? | · Radiation and Dual Checkpoint Blockade Activates Non-Redundant Immune … | · In vitro characterization of the anti-PD-1 antibody nivolumab, BMS-936… |
| 3 | · CD28 and ITK signals regulate autoreactive T cell trafficking | · Treatment-related mortality with bevacizumab in cancer patients: a met… | · Beyond melanoma: inhibiting the PD-1/PD-L1 pathway in solid tumors. |
| 4 | · Pharmacist participation on physician rounds and adverse drug events i… | · Beyond melanoma: inhibiting the PD-1/PD-L1 pathway in solid tumors. | · Radiation and Dual Checkpoint Blockade Activates Non-Redundant Immune … |
| 5 | · Chimeric antigen receptor-modified T cells for acute lymphoid leukemia… | · Adverse Events Associated With the Treatment of Multidrug-Resistant Tu… | · Cancer-Associated Fibroblasts Neutralize the Anti-tumor Effect of CSF1… |

Top window (passages 1–20, 3960 prompt tokens, 13.3 s; relevant passages: [10]):

```
[10] > [1] > [9] > [14] > [15] > [16] > [17] > [18] > [19] > [20] > [13] > [8] > [11] > [12] > [2] > [3] > [4] > [5] > [6] > [7]
```
Parsed: 20 ids, 0 missing, 0 duplicates.


## scifact — query 569 (largest loss vs BM25)

**Query:** In adult tissue, most T cells are memory T cells.

nDCG@10: BM25 100.0 · cross-encoder 100.0 · RankZephyr 0.0

| rank | BM25 | cross-encoder | RankZephyr |
|---|---|---|---|
| 1 | ★ Early life compartmentalization of human T cell differentiation and re… | ★ Early life compartmentalization of human T cell differentiation and re… | · Central memory and effector memory T cell subsets: function, generatio… |
| 2 | · Tissue-resident memory T cells: local specialists in immune defence | · Tissue-resident memory T cells: local specialists in immune defence | · T cell memory. |
| 3 | · Prox1 Is Required for Granule Cell Maturation and Intermediate Progeni… | · Central memory and effector memory T cell subsets: function, generatio… | · The descent of memory T-cell subsets |
| 4 | · A local macrophage chemokine network sustains protective tissue-reside… | · T cell memory. | · Cytokine control of memory T-cell development and survival |
| 5 | · A neuroimaging investigation of the association between aerobic fitnes… | · Increased sensitivity of antigen-experienced T cells through the enric… | · Maintaining the norm: T-cell homeostasis |

Top window (passages 1–20, 3948 prompt tokens, 19.9 s; relevant passages: [1]):

```
[11] > [12] > [13] > [14] > [15] > [16] > [17] > [18] > [2] > [4] > [7] > [19] > [20] > [1] > [10] > [3] > [6] > [9] > [8] > [5]
```
Parsed: 20 ids, 0 missing, 0 duplicates.


## nfcorpus — query PLAIN-977 (largest gain over both BM25 and the cross-encoder)

**Query:** crib death

nDCG@10: BM25 0.0 · cross-encoder 0.0 · RankZephyr 46.9

| rank | BM25 | cross-encoder | RankZephyr |
|---|---|---|---|
| 1 | · Apoptosis induced by death receptors. | · Apoptosis induced by death receptors. | ★ Relation of beta-casomorphin to apnea in sudden infant death syndrome. |
| 2 | · Cardiovascular mortality in men with erectile dysfunction: increased r… | · Sulforaphane protects human chondrocytes against cell death induced by… | · Apoptosis induced by death receptors. |
| 3 | · The diet and 15-year death rate in the seven countries study. | · Death receptor ligands in tumors. | · Death receptor ligands in tumors. |
| 4 | · Death receptor ligands in tumors. | · Epidemiology of Sudden Cardiac Death: Clinical and Research Implicatio… | · FADD: a regulator of life and death. |
| 5 | · Systematic Review of the Incidence of Sudden Cardiac Death in the Unit… | · Systematic Review of the Incidence of Sudden Cardiac Death in the Unit… | · Curcumin induces apoptosis in human melanoma cells through a Fas recep… |

Top window (passages 1–20, 3949 prompt tokens, 13.3 s; relevant passages: [11]):

```
[11] > [1] > [4] > [10] > [19] > [18] > [14] > [15] > [16] > [17] > [5] > [6] > [13] > [7] > [9] > [20] > [3] > [8] > [2] > [12]
```
Parsed: 20 ids, 0 missing, 0 duplicates.


## nfcorpus — query PLAIN-2620 (largest loss vs BM25)

**Query:** Phytates for the Treatment of Cancer

nDCG@10: BM25 59.1 · cross-encoder 29.8 · RankZephyr 32.7

| rank | BM25 | cross-encoder | RankZephyr |
|---|---|---|---|
| 1 | ★ Phytate levels and bone parameters: a retrospective pilot clinical tri… | · Chemoprevention of breast cancer by dietary compounds. | ★ Dietary suppression of colonic cancer. Fiber or phytate? |
| 2 | ★ The role of phytic acid in legumes: antinutrient or beneficial functio… | ★ Dietary suppression of colonic cancer. Fiber or phytate? | · Whole grains and human health. |
| 3 | ★ Phytate in foods and significance for humans: food sources, intake, pr… | · Do phytoestrogens reduce the risk of breast cancer and breast cancer r… | · Modulation of angiogenesis by dietary phytoconstituents in the prevent… |
| 4 | ★ Phytate (myo-inositol hexaphosphate) and risk factors for osteoporosis… | · Modulation of angiogenesis by dietary phytoconstituents in the prevent… | · Chemoprevention of breast cancer by dietary compounds. |
| 5 | ★ Ascorbic acid prevents the dose-dependent inhibitory effects of polyph… | ★ The role of phytic acid in legumes: antinutrient or beneficial functio… | · Methionine dependency and cancer treatment. |

Top window (passages 1–20, 3960 prompt tokens, 13.4 s; relevant passages: [1, 2, 3, 4, 5, 6, 7, 9, 16, 18]):

```
[9] > [10] > [13] > [12] > [11] > [15] > [18] > [14] > [16] > [17] > [19] > [20] > [5] > [7] > [8] > [2] > [3] > [4] > [6] > [1]
```
Parsed: 20 ids, 0 missing, 0 duplicates.


## arguana — query test-economy-epehwmrbals-con02a (largest gain over both BM25 and the cross-encoder)

**Query:** There is nothing wrong with individualised standards. It is the question on implementing them better and not raising standards The chances that these international labour standards are even relevant to these developing nations are low. For example, India need not ratify the two core conventions on protecting trade union rights because these are rights that pertain to workers in formal employment. A majority of India’s workforce is not in formal employment, and hence not covered by any legal provisions. Similarly in many developing economies a large portion of the workforce is engaged in subsistence farming, something that labour standards are never going to apply to as those involved will do whatever they need to in order to get by. Therefore, there needs to be a different standard applied to the situation specific problems. What needs to be recognised is how no to low labour standards in developing countries can be a significant improvement over the only alternative that was previously available; subsistence farming. One size fits all does not work in such a diverse global economy and donors should recognise the benefits of helping development to bring people out of subsistence farming.

nDCG@10: BM25 0.0 · cross-encoder 0.0 · RankZephyr 100.0

| rank | BM25 | cross-encoder | RankZephyr |
|---|---|---|---|
| 1 | · economic policy employment house would make raising business and labou… | · economic policy employment house would make raising business and labou… | ★ economic policy employment house would make raising business and labou… |
| 2 | · economic policy employment house would make raising business and labou… | · economic policy employment house would make raising business and labou… | · economic policy employment house would make raising business and labou… |
| 3 | · economic policy employment house would make raising business and labou… | · economic policy employment house would make raising business and labou… | · economic policy employment house would make raising business and labou… |
| 4 | · economic policy employment house would make raising business and labou… | · economic policy employment house would make raising business and labou… | · economic policy employment house would make raising business and labou… |
| 5 | · economic policy employment house would make raising business and labou… | · economic policy employment house would make raising business and labou… | · economic policy employment house would make raising business and labou… |

Top window (passages 1–20, 3977 prompt tokens, 13.4 s; relevant passages: [11]):

```
[11] > [1] > [4] > [5] > [7] > [3] > [6] > [9] > [15] > [8] > [16] > [10] > [17] > [18] > [2] > [14] > [12] > [19] > [20] > [13]
```
Parsed: 20 ids, 0 missing, 0 duplicates.


## arguana — query test-philosophy-npppmhwup-pro02a (largest loss vs BM25)

**Query:** Overcomes prejudice Affirmative action is required to overcome existing prejudice in universities’ admissions procedures. There is clear prejudice in the job market, as shown in a study by Marianne Bertrand, an associate professor at the University of Chicago Graduate School of Business, and Sendhil Mullainathan of Massachusetts Institute of Technology. [1] [2] Following this line of thinking, it is therefore not a far-fetched idea that admissions departments in top universities are likely to be discriminating against applicants from minority backgrounds, even if this process is not deliberate. A senior academic will look to see in applicants qualities they see in themselves, so, given the overwhelmingly white, affluent, male makeup of the academic community, minorities are at a disadvantage even if the admissions officer is not intending to discriminate against them. Prejudice towards certain types of applicants is blatantly unfair, and also undermines meritocracy (as explained above). Since we do not expect applicants from minority backgrounds to actually be worse applicants, it makes sense to require universities to take more of them, so as to protect the system from any bias that may exist. [1] Bertrand, M. “Racial Bias in Hiring”. Spring 2003. [2] BBC News Magazine. “Is it wrong to note 100m winners are always black?” August 27, 2011.

nDCG@10: BM25 100.0 · cross-encoder 38.7 · RankZephyr 0.0

| rank | BM25 | cross-encoder | RankZephyr |
|---|---|---|---|
| 1 | ★ niversity philosophy political philosophy minorities house would use p… | · ucation secondary university philosophy religion minorities house beli… | · ucation secondary university philosophy religion minorities house beli… |
| 2 | · niversity philosophy political philosophy minorities house would use p… | · niversity philosophy political philosophy minorities house would use p… | · ucation secondary university philosophy religion minorities house beli… |
| 3 | · Universities don’t have unlimited places available Universities cannot… | · ucation secondary university philosophy religion minorities house beli… | · ucation secondary university philosophy religion minorities house beli… |
| 4 | · niversity philosophy political philosophy minorities house would use p… | · niversity philosophy political philosophy minorities house would use p… | · ucation secondary university philosophy religion minorities house beli… |
| 5 | · teaching university house would abolish standardized tests university … | ★ niversity philosophy political philosophy minorities house would use p… | · ucation secondary university philosophy religion minorities house beli… |

Top window (passages 1–20, 3967 prompt tokens, 14.7 s; relevant passages: [1]):

```
[16] > [18] > [15] > [10] > [11] > [19] > [7] > [2] > [4] > [17] > [8] > [1] > [12] > [14] > [6] > [5] > [13] > [3] > [20] > [9]
```
Parsed: 20 ids, 0 missing, 0 duplicates.

