# Zenodo registration for v1.0.0

The intended archival object is the published, approved GitHub source snapshot tagged `v1.0.0`. It contains the reproducible code, metadata-scrubbed image, numerical tables and publication figures. Check its [rights notices](../LICENSE.md) first. Its mixed licensing must remain visible in the Zenodo description.

## Automatic archival

1. Sign in to Zenodo and link the GitHub account with access to the public repository.
2. In Zenodo’s GitHub settings, select **Sync now**, enable the approved public repository, and verify that the integration is enabled.
3. Publish the approved GitHub release after enabling the integration. A tag by itself is insufficient. Inspect the archived GitHub source snapshot, Zenodo publication status, and resulting version DOI. [Enable the repository](https://help.zenodo.org/docs/github/enable-repository/) · [Archive a release](https://help.zenodo.org/docs/vcs/archive-software/vcs-upload/)
4. Verify the title *Image Super-Resolution Lab*, creator Emre Yurga, release version 1.0.0, code repository URL, and software resource type. The project uses [CITATION.cff](../CITATION.cff). Record the version-specific DOI for this release in the release notes and subsequent citation metadata after Zenodo issues it. The concept DOI identifies the project across versions. [Software metadata](https://help.zenodo.org/docs/vcs/describe-software/)

## If v1.0.0 is already published when you connect

The integration ingests new releases. To preserve the exact existing v1.0.0 without retagging it, create a manual Zenodo software deposit from the verified GitHub v1.0.0 source archive. Record the repository and release URL, creator, version, and mixed rights in the deposit. Inspect archive contents and publication metadata before publishing. Obtain separate authorization before creating or publishing a Zenodo record. [GitHub guidance](https://docs.github.com/en/repositories/archiving-a-github-repository/referencing-and-citing-content)
