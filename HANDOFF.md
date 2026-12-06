# Handoff: PhD project state (6 December 2026)

Context for another Claude session (e.g. in VS Code). It summarises a long chat with Claude on claude.ai. Read this first, then open the files listed below. The paths are relative to the repository root unless they start with `C:\`.

## 1. Who and what

- **Student:** Lyinder Swale, PhD in Information Management, NOVA IMS (Lisbon), student ID 20260007. Started in September 2026. Supervisors: Tiago Oliveira and Catarina Neves.
- **GitHub:** `lyinder`. Repository: https://github.com/lyinder/ML_ASSIMILATION_STUDY (renamed from `ml_assimilation_study`; the old URL redirects). It is **public**, so do not commit paywalled PDFs or copied abstracts.
- **Local working folder (Windows):** `C:\Users\lyind\OneDrive\PhD Files\`
- **How she likes to work:**
  - British spelling, no em dashes, warm human tone.
  - Direct, advisor-level critique.
  - Mark AI-drafted text as a draft to rewrite in her own voice. She does not want ghost-written work.
  - Deliverables as Word or PDF, not Notion pages.
  - AI adoption topics use an EU context.
  - Ask clarifying questions only when the answer changes what you do.

## 2. The thesis: "When Expertise Meets AI"

Working title of the Research Seminar I proposal: *When Expertise Meets AI: Occupational Identity, Identity Work and Researchers' Assimilation of Generative AI*.

### The model

**Occupational identity → AI identity threat → three identity-work strategies → AI assimilation.**

- **Occupational identity** has two facets: investment in the craft, and security in the profession.
- **AI identity threat** follows from that identity.
- **The three identity-work strategies** come from Ahuja, Pemer & Mastio (2026), *Information and Organization* 36, 100626:
  - contesting;
  - compromising;
  - connecting, reframed as connecting "through audiences" such as students, reviewers, co-authors and funders.
- **AI assimilation** means depth and breadth of post-adoption use (Fichman & Kemerer 1997; Hsieh & Wang 2007). It is the main outcome.
- The strategies are **antecedents, not determinants** of assimilation. They are tested beyond performance expectancy (PE), effort expectancy (EE) and facilitating conditions (FC).
- **Career stage** (early-career vs senior) moderates the model.
- The effects are reciprocal over three waves.
- **Humanistic and instrumental outcomes** are a distal extension.
- **Sample:** academic researchers only.

**The bridge to assimilation.** Ahuja et al. do not study assimilation. Mishra et al. (2012, *ISR*) link physician identity to the depth of EHR assimilation. Ahuja cites Mishra as part of the "stabilisation" view they challenge. The proposal reconciles the two this way: Mishra supplies the outcome, and Ahuja shows the path to it may not be stable. That is why the design is longitudinal.

### Three studies

1. **Study 1:** weight and meta-analysis of drivers of individual post-adoption AI use (93 papers). It follows Jeyaraj et al. (2006) and the Oliveira-group style of Baptista & Oliveira (2016) and Cavalcanti, Oliveira & Santini (2022).
2. **Study 2:** semi-structured interviews with 15 to 25 researchers.
3. **Study 3:** three-wave survey analysed with PLS-SEM.
4. **Possible extra paper:** a scale-development paper for contesting, compromising and connecting.

### Open decisions for the supervisors

- PLS-SEM vs a longitudinal method (e.g. RI-CLPM, Hamaker 2015).
- How to operationalise connecting through audiences.
- Whether to do the scale paper.
- Paywalled papers and other databases for Study 1.
- Recruitment.
- Target journals.
- The proposal deadline is still unknown, so the timeline uses 2027 placeholders.

## 3. The 93 papers (Study 1): where they are

| What | Path |
|---|---|
| List of all 93 papers with DOI links, journal, data type and review ID | `literature-review/README.md` |
| Zotero/RIS import of the 93 papers (no abstracts, because the repo is public) | `literature-review/Final_93_papers.ris` |
| Original coded meta-analysis table, beta version (767 relationships, 94 datasets, because paper 365 has a China and a UK sample) | `literature-review/Meta_analysis_table_93_papers.xlsx` |
| **Revised coding after a sceptical audit (use this one)** | `literature-review/Meta_analysis_table_revised.xlsx` and `C:\Users\lyind\OneDrive\PhD Files\Meta_analysis_table_revised.xlsx` |
| **PDF location of each of the 93 papers** | `literature-review/pdf_locations_93.csv` |
| Weight and meta-analysis method paper used as the template (Cavalcanti et al. 2022) | `C:\Users\lyind\OneDrive\PhD Files\Weight and Meta Analysis Oliveira.pdf` |

### Where the PDFs are

All 93 PDFs are on Lyinder's Windows PC (checked 6 Dec 2026):

- **76 are in Zotero storage:** `C:\Users\lyind\Zotero\storage\<8-character key>\<Author - Year - Title>.pdf`
- **17 are in Downloads:** `C:\Users\lyind\Downloads\`. Their files are named by DOI (`WMA_10.1007_...pdf`, `s10639-...pdf`) or by publisher code (`1-s2.0-...-main.pdf`, `dsl_2023_60.pdf`, `manuscript_jchrm0831.pdf`).

The exact path of every paper, keyed by review ID, is in **`literature-review/pdf_locations_93.csv`** (a copy is in OneDrive PhD Files). Join it to the coded table on `Review ID` / `ID`. Paper 365 has two samples (365-CN and 365-UK) in one PDF.

The PDFs themselves are not in the repo, because it is public and most of them are paywalled. Downloads also holds other WMA_ PDFs that did not make the final 93; trust the CSV, not the folder.

### Sample facts

- **Papers:** 93 (58 report correlation matrices; 35 report standardised β only).
- **Relationships:** 767.
- **Sample size:** about 38,800 workers in total; median n = 329 (range 59 to 2,654).
- **Years:** 80 papers are from 2025 to 2027.
- **Countries:** China 19, India 7, and few European samples.
- **Analysis method:** PLS-SEM in 63 of 94 datasets.
- **Theories:** TAM 42, UTAUT 37, UTAUT2 14.
- **Occupations:** teachers and academics 36 datasets. Only one study looks at researchers' use of AI for research itself (Acosta-Enriquez et al. 2025, Peru, n = 302).

### Structure of the coded table (sheet `table`)

**Columns A to T (the original coding):**

| Columns | Content |
|---|---|
| A to J | ID, title, authors, year, journal, country, sample size (text), sample type, technology, method |
| K | construct as named in the paper |
| L | harmonised explanatory group |
| M | target as named in the paper |
| N | harmonised target group |
| O | r |
| P | Peterson & Brown estimate (live formula `r = β + .05` if β ≥ 0) |
| Q | joined r (live formula) |
| R | standardised β |
| S | Significant (p < .05) |
| T | significance source |

Coding rules and paper-specific decisions are on the `Coding notes` sheet.

**Columns U to AD (added in the audit):**

- U and V: revised explanatory and target groups.
- W: level of analysis.
- X: expected sign.
- Y: observed sign (formula).
- Z: "significant in expected direction" (formula).
- AA: use dimension.
- AB: numeric n.
- AC: audit flags.
- AD: whether the row changed group.

**Other sheets:** `Audit summary`, `Variable audit` (all 362 labels mapped from old to new group, with a reason), and `Revised weights` (live COUNTIFS weights by target and group, with direction-checked and individual-level-only versions).

### Main audit findings

**What was wrong:**
- The original groups mixed levels of analysis. Individual UTAUT facilitating conditions were pooled with organisation-level TOE constructs.
- Unrelated constructs sat in one group:
  - "AI literacy" included TPACK and even knowledge transfer;
  - religiosity sat with pedagogical beliefs;
  - risk sat with anxiety, barriers, resistance and a positive security construct;
  - Hofstede dimensions were pooled together.
- Some outcomes coded as use were not use (innovative teaching behaviour, use performance).
- Significant effects in the wrong direction still counted as support.

**The scale of the changes:** 143 labels moved or split, 1 excluded, 42 groups became 69, 283 rows changed group and 231 rows are flagged.

**Revised weights, target AI use:**

| Predictor | Before | After |
|---|---|---|
| Facilitating conditions | .80 (best) | .77, 20/26 (no longer best) |
| Perceived risk | .81 (best) | .71, 5/7, direction-checked |
| AI literacy | .78 on 18 tests | only 3 tests are really AI literacy |
| Effort expectancy | | about .50, direction-checked |

**Robust under every check:**
- For AI use: intention (.91, 43/47), PE (.82) and habit (1.00).
- For intention: PE (.89), habit (.90), attitude (.80) and personal innovativeness (.83).

**Possibly organisation-level papers:** 42, 62, 120, 419, 566, 834, 1132. Decide whether to drop them or run them as a sensitivity check.

**Paper 42 (Spain, local government, WarpPLS):**
- The reported β = 1.04 for AI adoption → administrative efficiency (r = .88) is impossible.
- Given r = .88 and .79, with .84 between the predictors, the betas should be about .74 and .17, not 1.04 and .27. The reported pair would give R² > 1.
- The paper's own suppression ratio (SSR) of 1.000 also contradicts it.
- Its Simpson's paradox ratio (SPR) of 0.833 suggests six paths, but only five are coded. Check for a missing path.
- Pooled r uses .88, so the meta-analysis is unaffected.

**Other rows to check against the PDFs:**
- 978: TS/TC labels.
- 1133: garbled path table.
- 337: DOI complexity has a positive β, so the items may be reverse-coded.
- 332: barriers raise intention.
- 16 rows with β > .80.
- 41 β-only rows with |β| > .50, where Peterson & Brown is unreliable.
- 13 suspect significance codes.

### Identity studies inside the 93

Five papers, 22 relationships:
- **Cioffi et al. 2026** (CHB Reports, n = 202): PE lowers identity threat, directly and through status loss.
- **Wang & Yang 2026** (Technovation, n = 1,698 content creators): adoption → threat → approach, avoidance and identity crafting.
- **Guo & Wei 2025** (Frontiers in Psychology, n = 635 older employees).
- **Bai & Hsieh 2026** (Frontiers in Psychology, n = 898 teachers): professional identity as a resource.
- **Turós et al. 2025** (Religions, n = 680 Hungarian Catholic teachers): calling increases AI concerns.

The gap: the papers that model threat treat it as an outcome of adoption, and none links the response to threat to the depth of use.

## 4. Research proposal (Research Seminar I)

**Files:**
- `research-proposal/RS1_Proposal_Swale_20260007_DRAFT.docx` and `.pdf`
- Also in `C:\Users\lyind\OneDrive\PhD Files\`
- Figure: `research-proposal/conceptual_model.png`

**Guidelines:**
- At most 10 pages of main text, excluding references, tables and figures.
- Times New Roman 12, 1.5 spacing, margins of at least 2 cm, APA referencing.
- File name `RS1_Proposal_Swale_20260007.pdf`.
- Behavioural track.

**Current draft:**
- About 3,300 words of main text, 14 PDF pages in total.
- It carries a red draft header to delete after she rewrites it.

**Section 2 (rewritten 6 Dec)** follows the Neves proposal and Cavalcanti et al. 2022 styles:
- 2.1 State of research
- 2.2 Weight analysis (Table 1), with inconsistent findings shown through named β values
- 2.3 Occupational identity
- 2.4 Threat and identity work
- 2.5 Ahuja et al.
- 2.6 Bridge to assimilation, three gaps, Figure 1
- Table 2: a Neves-style review of 10 identity studies (Authors, Context, Theory, Findings, Comments)

**Needs updating:** Table 1 and section 2.2 still use the **old** weights. Update them once the supervisors decide on organisation-level papers and direction-checked weights. Strich (2021) and Craig (2019) in Table 2 were described from general knowledge, so verify them against the PDFs.

## 5. Other material in the repo

- **`ai-identity-work-presentation/`:** the course presentation on Ahuja et al. (v10 pptx and pdf with speaker notes), the paper (open access, CC BY), and `Presentation_script.md`. In the discussion, Tiago asked what the relevance of the Ahuja paper was to her research.
- **`prep/`, `cluster/`, `model/` and the root `README.md`:** an earlier Stack Overflow Developer Survey 2023 to 2026 AI analysis. It harmonises the data, focuses on EU professional developers, and runs LCA clustering and structural estimates. The 2026 holdout split is protected by `holdout_2026_SPLIT_PROTOCOL.txt` and `holdout_2026_SHA256SUMS.txt`; do not touch the holdout.

## 6. Suggested next steps

1. Check the flagged rows against the PDFs (paths in `literature-review/pdf_locations_93.csv`), starting with papers 42, 978, 1133, 337 and 332.
2. Decide with the supervisors on organisation-level papers and direction-checked weights. Then update proposal Table 1 and section 2.2.
3. Run the random-effects meta-analysis on the joined r, with and without the β-only papers and the |β| > .50 estimates as sensitivity checks.
4. Extend the search beyond Scopus (e.g. Web of Science) and retrieve the 49 paywalled papers.
