# ICRA 2027 Template and Submission Notes

This paper workspace follows the current ICRA 2027 submission requirements verified on 11 September 2026.

## Hard format constraints

- The complete paper is limited to 8 pages.
- The 8 pages include text, figures, tables, acknowledgments, bibliography, and references.
- The submission must use the ICRA double-column format on US Letter paper.
- ICRA 2027 uses double-anonymous review. The review manuscript must omit authors and affiliations.
- Supplementary paper pages are not available outside the 8-page limit. A separate video is allowed under the conference rules.
- Reviewers are not required to inspect external links. All evidence required for the claims must appear in the manuscript.

Official ICRA 2027 call for papers:
https://2027.ieee-icra.org/contribute/call-for-icra-2027-papers-now-accepting-submissions/

Official PaperCept manuscript support page:
https://backstage.papercept.net/conferences/support/

## LaTeX setup

The official PaperCept support materials use the IEEE conference class distributed by PaperCept. Download the official `ieeeconf.zip` and IEEE bibliography style package from the PaperCept support page. Place `ieeeconf.cls` and `IEEEtran.bst` beside `main.tex` before compiling.

The ICRA shell in `main.tex` uses:

```tex
\documentclass[letterpaper,10pt,conference]{ieeeconf}
\IEEEoverridecommandlockouts
\overrideIEEEmargins
```

The class and bibliography style are not copied into this repository so that the submission always uses the current official conference artifacts.

## Anonymous review checklist

Before generating the review PDF, verify that the source contains no author names, affiliations, grant identifiers, laboratory names, identifying repository URLs, PDF metadata, or phrases such as `our previous work` that reveal authorship. Cite prior related work in the third person exactly as other literature.

## Page-budget target

- Page 1: abstract, introduction, and system/privacy-boundary figure.
- Page 2: end of introduction, compact related work, problem and threat model.
- Pages 3 to 4: coordination mechanism, privacy accounting, and allocation derivation.
- Page 5: RQ1 mechanism validation.
- Page 6: RQ2 matched-budget main results.
- Page 7: RQ3 generalization, causal ablations, communication, and latency.
- Page 8: limitations, conclusion, and references.

The page budget is a planning target rather than permission to alter margins or typography. Never reduce the official font size or margins to force content into eight pages.
