# Releasing horizoneval

Releases go to PyPI from GitHub Actions by trusted publishing (`.github/workflows/release.yml`); no API token is
stored anywhere.

## One-time setup (a PyPI account owner)

1. On PyPI, open *Your projects → Publishing → Add a new pending publisher* (for the first release the project does
   not exist yet, so it is a *pending* publisher) and enter: project name `horizoneval`, owner `kausalflow`,
   repository `horizoneval`, workflow `release.yml`, environment `pypi`.
2. Optional, to rehearse on TestPyPI: the same on test.pypi.org with environment `testpypi`.
3. In the GitHub repository, *Settings → Environments*, create `pypi` (and `testpypi`). Adding yourself as a
   required reviewer on `pypi` makes every upload wait for a click.

## Each release

1. Set `version` in `pyproject.toml` and move the `CHANGELOG.md` entry from "unreleased" to the date.
2. Push to main and wait for the tests (including the `package` job, which installs the built wheel with the newest
   dependencies).
3. Optional rehearsal: run the *release* workflow by hand (*Actions → release → Run workflow*); it builds and
   uploads to TestPyPI. Then `pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ horizoneval`.
4. Tag and push: `git tag v0.1.0 && git push origin v0.1.0`, or on GitHub *Releases → Draft a new release*, type
   the new tag `v0.1.0` on `main` and publish it (this works from a phone). The workflow checks that the tag matches
   `pyproject.toml`, builds, uploads to PyPI and creates the GitHub release (or attaches the files to yours).

A version on PyPI can never be uploaded again, even after deleting it, so a broken release is fixed by a new version.
