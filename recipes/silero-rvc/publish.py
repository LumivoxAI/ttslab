"""Publish the approved W640 release, never the training directory."""

import argparse
import hashlib
from urllib.request import urlopen

from huggingface_hub import CommitOperationAdd, HfApi, ModelCard, hf_hub_url

from paths import HERE, SHARED

REPO = "LumivoxAI/silero-rvc-bridge"
TAG = "v1.0.0"
WEIGHTS = "model.safetensors"
SHA256 = "a6dad13e1f0afb84ade58cb8a247a6c7a109e397872c7aa9ec2422d4957fa9c8"
# https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.txt
LICENSE_SHA256 = "e66c269d4819aaab34b49ef5220c4ddab6756f21bb5180761a4eb8561f2b7bbd"


def release_files():
    root = SHARED / "model/rvc/bridge"
    weights = root / WEIGHTS
    digest = (root / "model.sha256").read_bytes()
    with weights.open("rb") as stream:
        if digest.strip() != SHA256.encode() or hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Not the approved {TAG} deployment")
    card = (HERE / "model-card.md").read_bytes()
    if ModelCard(card.decode()).data.license != "cc-by-nc-sa-4.0" or SHA256.encode() not in card:
        raise ValueError("Check release license and digest in model card")
    license_text = (HERE / "LICENSE-W640").read_bytes()
    if hashlib.sha256(license_text).hexdigest() != LICENSE_SHA256:
        raise ValueError("Unexpected Creative Commons license text")
    return {WEIGHTS: weights, "model.sha256": digest, "README.md": card, "LICENSE": license_text}


def verify_public(revision, files):
    for name, content in files.items():
        expected = SHA256 if name == WEIGHTS else hashlib.sha256(content).hexdigest()
        with urlopen(hf_hub_url(REPO, name, revision=revision), timeout=90) as response:
            if hashlib.file_digest(response, "sha256").hexdigest() != expected:
                raise ValueError(f"Public download mismatch: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=[TAG])
    parser.add_argument("--dry-run", action="store_true", help="Check inputs without accessing the Hub")
    args = parser.parse_args()
    files = release_files()
    print(REPO, TAG, SHA256, *files, sep="\n")
    if args.dry_run:
        return

    api = HfApi(endpoint="https://huggingface.co", token=True)
    org = REPO.split("/")[0]
    if org not in {entry["name"] for entry in api.whoami()["orgs"]}:
        raise SystemExit(f"Join the {org} organization before publishing")
    api.create_repo(REPO, private=False, exist_ok=True)
    info = api.model_info(REPO)
    if info.private or info.gated:
        raise SystemExit("Expected a public, ungated repository")
    tags = {tag.name: tag.target_commit for tag in api.list_repo_refs(REPO).tags}
    if TAG in tags:
        verify_public(TAG, files)
        print(f"Verified existing {TAG} at {tags[TAG]}; no changes")
        return
    unexpected = {item.rfilename for item in info.siblings} - files.keys() - {".gitattributes"}
    if unexpected:
        raise SystemExit(f"Unexpected repository contents: {sorted(unexpected)}")
    commit = api.create_commit(
        repo_id=REPO,
        operations=[CommitOperationAdd(name, source) for name, source in files.items()],
        commit_message=f"Release W640 {TAG}",
        parent_commit=info.sha,
    )
    verify_public(commit.oid, files)
    api.create_tag(REPO, tag=TAG, revision=commit.oid)
    if HfApi(token=False).model_info(REPO, revision=TAG).sha != commit.oid:
        raise ValueError("Public tag does not resolve to the verified commit")
    print(commit.commit_url)


if __name__ == "__main__":
    main()
