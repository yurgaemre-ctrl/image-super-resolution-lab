# Publication and public-release checklist

## Completed in Phase 12

- [x] Preserve the experimental metrics and historical graphics.
- [x] Verify seven method scores against saved images and compare the ensemble with individual replicates.
- [x] Document float64 scoring and the shared-float32 verification convention for archived predictions.
- [x] Regenerate the publication panels with source and ZSSR-inspired labels. Verify crop framing and prepare captions.
- [x] Check local Git history and metadata and document release decisions below.
- [x] Draft the article, bibliography, artifact manifest, and environment recipe.

## Before release

- [ ] Review and approve article prose, figure sequence, captions, and photographic credit.
- [ ] Decide on code license and photographic permissions independently. No license has been selected or applied.
- [ ] Review author and committer identity exposure in the intended public history, including email fields, and review the historical journal's workplace references. The article contains no employer or colleague identifier.
- [ ] Review or strip the EXIF user comment, capture timestamp, and Photoshop IPTC resource before any source distribution. Retain the archived original privately. If offering a metadata-scrubbed public copy, publish a separate hash and distinguish the copy from the byte-identical research input.
- [ ] Decide on source access. For a redistributable replacement image, establish a separate reference run and expected outputs.
- [ ] Test the documented CUDA recipe in a clean checkout and verify downloads, metric tolerances, and artifacts. Confirm the official release checkpoints may be used or redistributed under their applicable terms before bundling anything.
- [ ] Verify project GitHub links after a release decision and review equations and figures in the Substack preview.
- [ ] Obtain explicit approval before any commit, push, repository visibility change, or article publication.

## Local history and metadata review

The review scanned credential indicators in historical named text blobs and commit messages across 24 commits reachable from local refs. It checked private-key markers, common token formats, credential-bearing URLs, and quoted secret assignments. No matching credential pattern was detected. This was a pattern scan of available local history, without access to server-side refs, issues, or external copies. Two distinct author/committer identities are present in commit headers. The GitHub account slug and research journal can connect the project to the author. Review both for the intended release audience.

The source JPEG contains EXIF, an ICC profile, and Photoshop resources. Top-level EXIF contains orientation, date/time and an EXIF subdirectory pointer. The nested EXIF contains a capture timestamp and UserComment; no GPS fields were returned by the metadata parser. Photoshop resources include an IPTC resource and its digest. Metadata payload values were deliberately omitted from this report. The tracked comparison panels and Phase 12 panels expose the photograph through their pixels and showed no EXIF or textual metadata in the local scan. Scientific PNGs showed ordinary Software and DPI metadata. The exact case-study JPEG, checkpoints, and predictions are ignored in the working tree and did not appear in the 24-commit tracked path history.

## Licensing decisions for the author

**Code.** Consider MIT for a short permissive license, or Apache-2.0 if an explicit patent grant is desirable. Limit the chosen scope to original project code and any documentation the author intends to license. Check dependencies and upstream terms before including any third-party code or weights. Link to trusted upstream checkpoint releases by default.

**Photographic assets.** The draft credits the author as photographer based on the supplied project history. Decide explicitly whether the JPEG and derivative comparisons may be distributed and whether permission extends to reuse. Options include retaining all rights while authorizing display on the project and Substack, or applying an explicit asset license such as CC BY 4.0 if downstream reuse is intended. State which files are covered and publish an attribution line. Keep the rights notice distinct from the code license.
