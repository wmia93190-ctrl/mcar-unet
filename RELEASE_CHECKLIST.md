# GitHub release checklist

Before making the repository public:

- Confirm with all co-authors and institutions that the MIT license and the copyright
  holder `Mia-1129 and contributors` are acceptable.
- Confirm that every dataset permits the described use and that no patient images,
  identifiers, absolute local paths, or private metadata are committed.
- The checkpoint is included directly because it is below GitHub's 100 MB per-file limit.
- Replace the provisional "manuscript under review" citation with the final paper citation,
  DOI, or preprint URL when available.
- Add the omitted morphological reconstruction details from
  `docs/MANUSCRIPT_METHODS_CORRECTION.md` during revision or proof correction.
- Verify whether the public implementation should enable the two source-only augmentations.
- Re-run training or at least inference on a held-out sample with the cleaned code and
  compare the masks and MCAR values against the original scripts.
- Add a representative, fully de-identified example ROI and output only if its license and
  ethics approval permit public redistribution.
- Create a fresh GitHub repository without auto-generating a README, license, or gitignore,
  then push this local repository.
