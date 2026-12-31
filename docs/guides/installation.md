# Install Switchyard

The CLI, local server and remote monitor share one executable. A self-contained build includes .NET 10. Model weights are a separate download with their own license terms.

## Choose a build

Look for a matching archive and `SHA256SUMS` on [GitHub Releases](https://github.com/gregbuehler/switchyard/releases). If the version you want is still in development, [build from source](#build-from-source). The examples below use v0.2.0.

| Platform | Archive | Execution |
| --- | --- | --- |
| Windows x64 | `switchyard-v0.2.0-win-x64.zip` | CPU, optional NVIDIA CUDA |
| Linux x64 with glibc | `switchyard-v0.2.0-linux-x64.tar.gz` | CPU, optional NVIDIA CUDA |
| macOS on Apple silicon | `switchyard-v0.2.0-osx-arm64.tar.gz` | CPU |

Start on CPU. [CUDA](cuda.md) needs a compatible NVIDIA driver and model layout. The [Metal projection experiment](examples.md#experimental-metal-projection) is available in a separate benchmark build. Preview binaries lack publisher signatures and macOS notarization.

## Linux and macOS

Run these commands from the download directory. Choose the archive for the current machine. The checksum covers the compressed file. Stop if verification fails.

```sh
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) build=switchyard-v0.2.0-osx-arm64 ;;
  Linux-x86_64) build=switchyard-v0.2.0-linux-x64 ;;
  *) echo "Use the source build for this platform" >&2; exit 1 ;;
esac
awk -v f="$build.tar.gz" '$2 == f' SHA256SUMS | shasum -a 256 -c -
```

On Linux, `sha256sum -c -` also works in place of `shasum -a 256 -c -`. After verification, extract the archive and add its directory to the current shell's search path.

```sh
tar -xzf "$build.tar.gz"
export PATH="$PWD/$build:$PATH"
switchyard --version
```

For a persistent installation, move the extracted directory to a permanent location and add that directory to your shell's `PATH`.

## Windows PowerShell

Run these commands in the download directory. The script checks the ZIP against the matching line in `SHA256SUMS` before extraction.

```powershell
$build = 'switchyard-v0.2.0-win-x64'
$archive = "$build.zip"
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash
if ((Get-Content -LiteralPath SHA256SUMS) -notcontains "$hash  $archive") {
    throw 'Checksum missing or incorrect'
}
Expand-Archive -LiteralPath $archive -DestinationPath .
$env:Path = "$(Resolve-Path $build);$env:Path"
switchyard --version
```

For a persistent installation, move the extracted directory to a permanent location and add that directory to your user `Path` in Windows.

## Build from source

Install the [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0). From the repository root, build the CLI for the current machine.

```sh
dotnet publish src/Switchyard -c Release --self-contained true -o bin
./bin/Switchyard --version
```

This build includes the .NET and ASP.NET Core runtimes in `bin`. Keep those files together. See the [release guide](../releasing.md) to package the runtime and CLI into a single executable as GitHub Actions does.

## First run

Follow the [quickstart](../../README.md#quickstart) for a small chat model. If you built from source, use `./bin/Switchyard` in place of `switchyard` in those examples. To use an existing file, pass its full path to `switchyard inspect`. Short names are resolved under `./models` relative to the working directory.

For an upgrade, stop any running server, unpack the new version to a fresh directory and update your `PATH`. Check `switchyard --version` before restarting the service. Keep model files outside the installation directory.
