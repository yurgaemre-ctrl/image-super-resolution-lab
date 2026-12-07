# Privacy and security review

## Local review findings

The audit covered all **24 commits reachable from local refs**, their named historical text blobs and commit messages, the tracked and intended publication files in the working tree, and local image metadata. It reviewed path names and content, using pattern checks for email, private keys, recognizable tokens, credential-bearing URLs, secret assignments, home-directory paths, workplace references and restricted-material markers. Image metadata was inspected separately. The subsequent remote review found no issues, pull requests, issue comments, Actions runs or Actions artifacts. See the [release review](release-readiness.md). Unreachable objects and third-party copies were outside the scope of this review.

| Area | Finding | Release decision |
|---|---|---|
| Git identity | Two distinct author/committer identity combinations occur in commit headers. The second uses the literal placeholder `YOUR_GITHUB_EMAIL` in two commits. It is not an email address. | The author approved the existing public attribution and historical commit headers. |
| Personal filesystem path | `metrics/realesrgan_model_hash.txt` contains a Windows user-profile path fragment in history. The current record contains the checkpoint filename. | The author approved publication of the historical path fragment. The current record retains the checkpoint fingerprint. |
| Workplace context | The historical journal mentions the workplace context. The manuscript mentions a colleague and work without identifying the colleague or employer. | The author approved the anonymous workplace context and existing history. |
| Credentials and restricted content | No credential or restricted-material pattern matches were detected in the audited historical text or commit messages. No proprietary dataset or checkpoint binary was found in tracked history. | The GitHub API review found no issue, pull-request or workflow material. Pattern checks cannot guarantee absence of secrets or establish ownership. |
| Image metadata | The archived JPEG has EXIF timestamps, an EXIF user comment, and Photoshop IPTC resources. The parser returned no GPS fields. Historical and publication comparison PNGs showed no EXIF or IPTC. Scientific PNGs carried software and DPI fields. Image pixels may still reveal scene content. | Use the metadata-scrubbed candidate for display after approval. Keep the archived JPEG and its metadata private unless separately approved. |
| Repository and photo attribution | Author attribution and the GitHub account slug are deliberate identifiers in the proposed release. | Approve public attribution and photographic display rights separately. |

## Metadata-scrubbed photograph

The candidate retains the embedded ICC profile and original JPEG image data. APP1 and APP13 metadata were removed without decoding and re-encoding the image. Pillow confirmed the same 960 × 1191 RGB dimensions, exact decoded RGB equality, and absence of research-source EXIF and IPTC payloads. The archived source file was preserved.

| File | Bytes | SHA-256 |
|---|---:|---|
| Archived `originals/cappadocia_original.jpeg` | 234198 | `69086e4521e80fddc740d577eef7cdde4bb64fcaa50c8c6130848d818c8afb3b` |
| Candidate `article/visuals/cappadocia_public.jpg` | 233916 | `4ae07cb14c7fe9321e571306dde8b236b220c95aff1747f53a5c1881564bc2b2` |
| Shared decoded RGB buffer | 3430080 | `8179acd7117ce0f18e1a54c32b1083a29356914ad3f4156041f45bbb343a9719` |

Phase 16 approves the metadata-scrubbed image as the distributable input. The source loader verifies both original file hashes and uses the scrubbed source when the private input is absent. No history was rewritten. The author accepted the residual privacy risks and authorized publication of the existing history. The two commit identity forms are the GitHub noreply address and the literal placeholder `YOUR_GITHUB_EMAIL`. The current checkpoint record now gives only the checkpoint filename, and the current journal omits the workplace software-installation detail. The historical records remain intact. See the [photographic rights notice](../LICENSES/PHOTOGRAPHIC-RIGHTS.md).
