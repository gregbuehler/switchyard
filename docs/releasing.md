# Releasing Switchyard

The [CI workflow](../.github/workflows/ci.yml) builds the same three self-contained packages on pull requests, pushes to `main`, manual runs and version tags. Only a **newly pushed version tag** can publish a GitHub Release. Running the workflow manually on a tag is a rehearsal.

| Trigger | Outcome after checks pass |
| --- | --- |
| Pull request or push to `main` | Compile, test, package and run each extracted CLI. |
| Actions → CI → Run workflow | Also upload `switchyard-bundle` with the three archives and `SHA256SUMS`. Download it within seven days. |
| Push a new `vMAJOR.MINOR.PATCH` tag | Also publish the bundle contents as individual assets with links to the tagged documentation and generated release notes. |

## Prepare a version

1. Set `Version` in [Switchyard.csproj](../src/Switchyard/Switchyard.csproj) to three decimal components, for example `0.2.0`. The CLI reads the assembly version and [packaging](../scripts/package.py) checks the tag against the project. Branches and suffixes such as `-rc.1` cannot trigger publication.
2. Update the [changelog](../CHANGELOG.md), [installation examples](guides/installation.md) and [compatibility table](../README.md#compatibility). Identify experimental features and any hardware that has not been verified.
3. Review the intended commit and its history for credentials, private data, large files and model weights. Check the [MIT license](../LICENSE), third-party notices and fixture redistribution terms. Review the visibility of build logs and artifacts.
4. Run the [contributor checks](../CONTRIBUTING.md) on a clean checkout. Repeat optional integrations for changes to accelerators, real-model templates or tool handling. The CI smoke test runs a synthetic MoE on CPU.

## Rehearse without a tag

In GitHub Actions, run **CI** manually on the candidate branch and check the commit SHA. Download `switchyard-bundle`, unpack it and follow the [installation checks](guides/installation.md). Test the [quickstart and HTTP client](../README.md#quickstart) from outside the source tree. A manual run never creates a tag or release.

For a local rehearsal use Python 3.9+ and the .NET 10 SDK. Choose the command for your machine and run it from the repository root.

```sh
python3 scripts/package.py linux-x64
python3 scripts/package.py osx-arm64
python3 scripts/package.py win-x64
```

On Windows, `py -3` can replace `python3`. An archive lands in `artifacts/` after the extracted binary reports its version and answers a generated GGUF prompt. The [publish profile](../src/Switchyard/Properties/PublishProfiles/Portable.pubxml) includes .NET and ASP.NET Core notices from the matching runtime packs. The build needs NuGet access on first use. Pass `--cross` only for local cross-compilation. That skips execution on the build host.

## Publish

Once the candidate has been approved, create an annotated tag on the tested commit. **Pushing this tag publishes the release.** Replace the example version when preparing later releases.

```sh
git tag -a v0.2.0 -m "Switchyard v0.2.0" <tested-commit-sha>
git push origin refs/tags/v0.2.0
```

Only the publishing job has `contents: write`. It uses the workflow token, verifies the remote commit and checks the downloaded archives against `SHA256SUMS`. The repository must allow GitHub Actions to create releases. No personal token is needed.

After publication, compare the downloaded assets with the checksums and run `switchyard --version`. Keep tags and published assets stable. For a transient failure, inspect the workflow and check for a partial draft before retrying. If a fix changes the source or an already published binary, prepare a new patch version.
