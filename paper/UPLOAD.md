# Uploading the paper to arXiv

**Status (28 December 2026): not ready.** Three tests are unfinished; their places in [`arxiv/main.tex`](arxiv/main.tex) are marked PENDING in red. `sh paper/build.sh` makes the upload file only when none are left.

## Before uploading (the author)
1. **Read the whole paper and check it.** arXiv holds each author fully responsible for the content, however it was written. Change anything you would not say yourself.
2. **Add your affiliation and contact**, and check that your name is written as you want it.
3. **Edit the "Use of AI tools" section** until it is exactly true. arXiv asks authors to report significant use of such tools and does not allow listing one as an author ([policy](https://info.arxiv.org/help/moderation/index.html)).
4. **Get an endorsement. Start this early.** First-time submitters need one ([rules](https://info.arxiv.org/help/endorsement.html)). A college email alone may not be enough; an established arXiv author in the field, best of all a professor who knows you, can endorse you personally. Start a submission, pick the category, and arXiv emails you a link to pass on.

## Upload
- File: `paper/arxiv_upload.tar.gz` (LaTeX source, references, figure).
- Suggested main category: cs.CV, with cs.AI as a cross-list. The endorsement is for the category you submit to.
- Comments field: "7 pages, 1 figure. Code and data: github.com/LochanPS/zahramun-memory-benchmark". Update the page count.
- License: your choice. CC BY 4.0 lets others reuse the text with credit; the arXiv default keeps more rights with you.

## If no endorser is found
Zenodo gives a permanent, citable link (DOI) without endorsement. A workshop is another route and adds peer review. arXiv does not peer review, so describe the paper as a preprint.
