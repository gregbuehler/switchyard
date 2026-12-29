# Time both CLIs from the same reader. Each observation gets a fresh process.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$Switchyard,
    [Parameter(Mandatory)][string]$Llama,
    [Parameter(Mandatory)][string]$OutDir,
    [ValidateSet('screen','measure')][string]$Mode = 'measure',
    [ValidateSet('0','0.5','0.95')][string]$CpuShare = '0'
)
$ErrorActionPreference = 'Stop'
$Model = (Resolve-Path -LiteralPath $Model).Path
$Switchyard = (Resolve-Path -LiteralPath $Switchyard).Path
$Llama = (Resolve-Path -LiteralPath $Llama).Path
$OutDir = (New-Item -ItemType Directory -Path $OutDir).FullName

$prompt = "// Implement bubble sort, insertion sort, quicksort and merge sort in C#.`npublic static class SortingAlgorithms`n{`n    public static void BubbleSort(int[] array)`n    {"
$limit = 257
if ($Mode -eq 'screen') {
    $prompt = 'public static IEnumerable<int> EvenNumbers(int max) {'
    $limit = 129
}
$sha = [Security.Cryptography.SHA256]::Create()
function Get-TextDigest([string]$value) {
    return [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($value))).Replace('-','').ToLowerInvariant()
}

function Measure-Completion([int]$round, [int]$position, [string]$id) {
    $label = "$round-$position-$id"
    $sy = $id -in @('fixed','rolling')
    $start = New-Object Diagnostics.ProcessStartInfo
    $start.UseShellExecute = $false
    $start.RedirectStandardError = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardInput = $true
    if ($sy) {
        $start.FileName = $Switchyard
        $placement = if ($id -eq 'fixed') { 'contiguous' } else { 'rolling' }
        $start.Arguments = "run `"$Model`" `"$prompt`" --temperature 0 --repeat-penalty 1 --max-tokens $limit --threads 8 --batch-size 32 --activations q8 --kv-cache f32 --cuda-kv 512 --cuda-mib 6190 --cuda-graphs --cuda-placement $placement --stats"
    } else {
        $start.FileName = $Llama
        $policy = if ($id -eq 'split') {
            # Leave layers 0..14 on CUDA, as with Switchyard's contiguous allocation.
            '-ot "blk\.(1[5-9]|[23][0-9]|4[0-7])\.ffn_(up|down|gate|gate_up)_exps=CPU"'
        } else {
            "-cmoe --moe-cache-mib 4860 --moe-cache-cpu-share $CpuShare"
        }
        $start.Arguments = "-m `"$Model`" --offline --no-display-prompt --no-conversation --no-warmup -lv 4 --samplers temperature --repeat-penalty 1 --temp 0 -n $limit -p `"$prompt`" -c 512 -b 32 -ub 32 -t 8 -tb 8 -ctk f32 -ctv f32 -fa on --fit off -ngl 99 --load-mode none $policy"
    }

    $bytes = New-Object IO.MemoryStream
    $buffer = New-Object byte[] 4096
    $chunks = New-Object 'Collections.Generic.List[double]'
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $proc = [Diagnostics.Process]::Start($start)
    try {
        $proc.StandardInput.Close()
        $errors = $proc.StandardError.ReadToEndAsync()
        $stream = $proc.StandardOutput.BaseStream
        while (($count = $stream.Read($buffer, 0, $buffer.Length)) -gt 0) {
            $now = $clock.Elapsed.TotalMilliseconds
            $chunks.Add($now)
            $bytes.Write($buffer, 0, $count)
            # Ignore the CLI's trailing line break when timing the last token.
            for ($i = $count - 1; $i -ge 0; $i--) {
                if ($buffer[$i] -notin @(10,13)) { $last = $now; break }
            }
        }
        $proc.WaitForExit()
        $log = $errors.GetAwaiter().GetResult()
        [IO.File]::WriteAllText("$OutDir/$label.log", $log)
        [IO.File]::WriteAllBytes("$OutDir/$label.out", $bytes.ToArray())
        if ($proc.ExitCode -ne 0) { throw "Process failed. See $label.log" }
    } finally {
        if (!$proc.HasExited) { $proc.Kill() }
        $proc.Dispose()
    }

    if ($sy) {
        if ($log -notmatch "(?m)^$limit tokens " -or $log -notmatch '\b1920 experts\b') {
            throw "Unexpected Switchyard token count or placement in $label.log"
        }
    } else {
        $steps = $limit - 1
        if ($log -notmatch "eval time = .*?/\s+$steps runs" -or
            $log -notmatch 'CUDA0 KV buffer size =\s+96\.00 MiB' -or
            ($id -eq 'split' -and $log -notmatch 'CUDA0 model buffer size =\s+6142\.11 MiB') -or
            ($id -eq 'cache' -and $log -notmatch 'CUDA0 MoE cache size =\s+4860\.16 MiB') -or
            ($Mode -eq 'measure' -and $log -notmatch 'prompt eval time = .*?/\s+37 tokens')) {
            throw "Unexpected llama.cpp token count or placement in $label.log"
        }
    }
    if ($chunks.Count -lt $limit * 0.9 -or $last -le $chunks[0]) {
        throw "Output was buffered in $label"
    }
    $text = [Text.Encoding]::UTF8.GetString($bytes.ToArray()).Replace("`r`n", "`n").TrimEnd("`n")
    $first = $chunks[0]
    $share = if ($id -eq 'cache') { $CpuShare } else { '' }
    $row = [ordered]@{
        round = $round; position = $position; policy = $id; cpu_share = $share
        prompt_sha256 = Get-TextDigest $prompt
        tokens = $limit; chunks = $chunks.Count; answer_sha256 = Get-TextDigest $text
        first_ms = [Math]::Round($first, 3); last_ms = [Math]::Round($last, 3)
        decode_tps = [Math]::Round(($limit - 1) * 1000 / ($last - $first), 4)
    }
    $line = $row | ConvertTo-Json -Compress
    $line | Add-Content -Encoding Ascii "$OutDir/runs.jsonl"
    Write-Output $line
}

if ($Mode -eq 'screen') {
    $position = 0
    foreach ($CpuShare in '0','0.5','0.95') {
        $position++
        Measure-Completion 0 $position cache
    }
} else {
    # A complete warm-up round followed by six counterbalanced blocks.
    $order = @('fixed','split','rolling','cache')
    $round = 0
    foreach ($sequence in '0123','0123','1032','2301','3210','0312','2130') {
        $position = 0
        foreach ($index in $sequence.ToCharArray()) {
            $position++
            Measure-Completion $round $position $order[[int]::Parse($index)]
        }
        $round++
    }
}
