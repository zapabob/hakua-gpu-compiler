# Hakua GPU Compiler publication

## Request and approach

Publish the compiler independently with an English project name, main
branch, Apache 2.0, a British English and Japanese README and the
cat-eared Hakua from zapabob/Strata. Keep the executable name gpucc.
The PC prompt was absent. Used the stricter MILSPEC, Start Gate,
DeepResearch, Security and visual design guidance.

## Changes and evidence

- README.md, docs/assets/hakua.svg, LICENSE, LICENSE-MIT and NOTICE.
  The SVG embeds the original Strata JPEG unchanged with vector lettering
  and masks. A hand-drawn version was rejected for distorted anatomy.
  Checked the revised layout at 728 px, parsed XML, compared the decoded
  image bytes with the original and checked 22 local Markdown links.
- Verified the C, C++ batch, CUDA batch and reverse_blocks commands from
  README on Windows. ptxas accepted the selected SM 120 kernel. The C
  example returned 42. Linux commands were not exercised here.
- Retrieved https://www.apache.org/licenses/LICENSE-2.0.txt for LICENSE.
  git hash-object LICENSE-MIT matches upstream/master:LICENSE exactly.
  The upstream MIT credit and the artwork source remain visible.
- Reviewed https://docs.github.com/en/pull-requests/how-tos/work-with-forks/detaching-a-fork.
  The settings browser lacked an authenticated session. Given the new
  repository name, used independent publication and left the original
  fork available for recovery. No repository deletion or force push.
- git bundle create build-win/fork-backup/gpucc.bundle --all and git
  bundle verify succeeded. Saved release metadata and both assets with
  gh api and gh release download. ZIP SHA-256 matched its checksum file
  bde2a56601d26aeecbd5afea8e81239b1356829ed731ba52c29e2521255bc157.
- gh repo create zapabob/hakua-gpu-compiler --public returned its new URL.
  API confirmed fork=false, public visibility and main as default.
  Renamed the old remote to fork-backup and set origin to the new repository.

## Review and remaining limits

Keep previous release bytes and licence intact. Historical releases are
not rebuilt with the new compiler. The original repository remains a
separate fork. Follow up with a new version when the experimental compiler
is ready. The Windows Strata build and GPU evidence are tracked separately.
