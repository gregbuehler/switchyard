using System.Net;
using System.Net.Http.Json;
using System.Text.RegularExpressions;

namespace Switchyard;

internal sealed partial class HuggingFace(HttpClient http, string directory, TextWriter output, TextWriter progress)
{
    private const string Hub = "https://huggingface.co";
    internal const string SearchHelp = "switchyard search <query> [--limit N]";
    internal const string PullHelp = "switchyard pull <owner/repo> [--list | --file path.gguf | --quant NAME] [--revision REF]";

    private sealed record Repository(string Id, long Downloads, string? Sha, Entry[]? Siblings);
    private sealed record Entry(string Rfilename, long Size, Blob? Lfs);
    private sealed record Blob(string Sha256);

    public static async Task<int> RunAsync(string[] args)
    {
        using var http = new HttpClient { MaxResponseContentBufferSize = 16 * 1024 * 1024 };
        http.DefaultRequestHeaders.UserAgent.ParseAdd($"Switchyard/{typeof(Options).Assembly.GetName().Version!.ToString(3)}");
        using var cancel = new CancellationTokenSource();
        void Interrupt(object? sender, ConsoleCancelEventArgs e)
        {
            e.Cancel = true;
            cancel.Cancel();
        }

        Console.CancelKeyPress += Interrupt;
        try
        {
            var hub = new HuggingFace(http, "models", Console.Out, Console.Error);
            await hub.ExecuteAsync(args, cancel.Token);
            return 0;
        }
        catch (OperationCanceledException) when (!cancel.IsCancellationRequested)
        {
            throw new IOException("Hugging Face request timed out. Retry the command.");
        }
        finally
        {
            Console.CancelKeyPress -= Interrupt;
        }
    }

    internal async Task ExecuteAsync(string[] args, CancellationToken token)
    {
        var usage = args[0] == "search" ? SearchHelp : PullHelp;
        if (args is [_, "--help" or "-h"])
        {
            output.WriteLine(usage);
            return;
        }
        if (args.Length < 2 || string.IsNullOrWhiteSpace(args[1]) || args[1].StartsWith('-'))
            throw new ArgumentException($"Use {usage}.");

        if (args[0] == "search")
        {
            var limit = 10;
            if (args.Length != 2 && (args is not [_, _, "--limit", var count] ||
                !int.TryParse(count, out limit) || limit is < 1 or > 50))
                throw new ArgumentException($"Use {SearchHelp} with a limit from 1 to 50.");
            await SearchAsync(args[1], limit, token);
            return;
        }

        var (revision, file, quant, list) = ParsePull(args);
        await PullAsync(args[1], revision, file, quant, list, token);
    }

    private static (string? Revision, string? File, string? Quant, bool List) ParsePull(string[] args)
    {
        var id = args[1];
        if (!IsRepository(id))
            throw new ArgumentException("Use a Hugging Face repository ID such as Qwen/Qwen3-0.6B-GGUF.");
        string? revision = null, file = null, quant = null;
        var list = false;
        for (var i = 2; i < args.Length; i++)
        {
            if (args[i] == "--list" && !list)
            {
                list = true;
                continue;
            }
            if (i + 1 >= args.Length || string.IsNullOrWhiteSpace(args[i + 1]) || args[i + 1].StartsWith('-'))
                throw new ArgumentException($"Use {PullHelp}.");
            switch (args[i])
            {
                case "--revision" when revision == null && args[i + 1].Split('/').All(IsIdentifier):
                    revision = args[++i];
                    break;
                case "--file" when file == null && IsModel(args[i + 1]):
                    file = args[++i];
                    break;
                case "--quant" when quant == null && IsIdentifier(args[i + 1]):
                    quant = args[++i];
                    break;
                default:
                    throw new ArgumentException($"Use {PullHelp}. Only single-file GGUF models are supported.");
            }
        }
        if ((file != null && quant != null) || (list && (file != null || quant != null)))
            throw new ArgumentException("Choose only one of --list, --file or --quant.");
        return (revision, file, quant, list);
    }

    private async Task PullAsync(string id, string? revision, string? file, string? quant, bool list, CancellationToken token)
    {
        var route = revision == null ? id : $"{id}/revision/{Uri.EscapeDataString(revision)}";
        var repo = await GetAsync<Repository>($"{Hub}/api/models/{route}?blobs=true", token);
        if (repo.Sha is not { Length: 40 } sha || !sha.All(char.IsAsciiHexDigit)
            || (revision is { Length: 40 } && revision.All(char.IsAsciiHexDigit)
                && !sha.Equals(revision, StringComparison.OrdinalIgnoreCase)))
            throw new InvalidDataException("Hugging Face did not return the expected commit.");

        var models = Files(repo).OrderBy(f => f.Rfilename, StringComparer.Ordinal).ToArray();
        if (models.Length == 0)
            throw new InvalidDataException($"No single-file GGUF models found in {id}.");
        var matches = models.Where(f => (file == null || f.Rfilename == file) &&
            (quant == null || MatchesQuant(f.Rfilename, quant))).ToArray();
        progress.WriteLine($"{id} @ {sha}");
        if (list || matches.Length != 1)
        {
            var writer = list ? output : progress;
            foreach (var entry in matches.Length == 0 ? models : matches)
                writer.WriteLine($"{entry.Size / 1048576d,10:F1} MiB  {entry.Rfilename}");
            if (list)
                return;
            var reason = matches.Length == 0 ? "No matching file" : "Multiple GGUF files";
            throw new ArgumentException($"{reason}. Select one with --file <path.gguf> or --quant <name>.");
        }

        var model = matches[0];
        if (model.Size < 24 || model.Lfs?.Sha256 is not { Length: 64 } digest || !digest.All(char.IsAsciiHexDigit))
            throw new InvalidDataException("Hugging Face did not provide a valid size and SHA-256 for this GGUF.");
        var path = string.Join('/', model.Rfilename.Split('/').Select(Uri.EscapeDataString));
        var url = $"{Hub}/{id}/resolve/{sha}/{path}";
        var target = Path.Combine(directory, Path.GetFileName(model.Rfilename));
        await DownloadAsync(url, target, model.Size, digest, token);
        output.WriteLine(target);
    }

    private async Task SearchAsync(string query, int limit, CancellationToken token)
    {
        var url = $"{Hub}/api/models?search={Uri.EscapeDataString(query)}&filter=gguf&gated=false&limit={limit}" +
            "&sort=downloads&direction=-1&expand=siblings&expand=downloads";
        var results = await GetAsync<Repository[]>(url, token);
        var found = false;
        foreach (var repo in results.OfType<Repository>())
        {
            var files = Files(repo).ToArray();
            if (!IsRepository(repo.Id) || files.Length == 0)
                continue;
            if (!found)
                output.WriteLine($"{"Downloads",10}  {"Repository",-44}  GGUF");
            var summary = files.Length == 1 ? files[0].Rfilename : $"{files.Length} files";
            output.WriteLine($"{repo.Downloads,10}  {repo.Id,-44}  {summary}");
            found = true;
        }
        if (found)
            progress.WriteLine("Use 'switchyard pull <owner/repo> --list' to see file names and sizes.");
        else
            output.WriteLine("No single-file GGUF models in these results. Try another query or increase --limit.");
    }

    private async Task<T> GetAsync<T>(string url, CancellationToken token)
    {
        using var response = await http.GetAsync(url, token);
        CheckStatus(response);
        return await response.Content.ReadFromJsonAsync<T>(token)
            ?? throw new InvalidDataException("Hugging Face returned empty metadata.");
    }

    private static void CheckStatus(HttpResponseMessage response)
    {
        var hint = response.StatusCode switch
        {
            HttpStatusCode.Unauthorized or HttpStatusCode.Forbidden => "Only public, ungated models are supported.",
            HttpStatusCode.NotFound => "Check the repository ID and revision.",
            HttpStatusCode.TooManyRequests => "Rate limit reached. Retry later.",
            _ => null
        };
        if (hint != null)
            throw new HttpRequestException($"Hugging Face returned {(int)response.StatusCode}. {hint}");
        response.EnsureSuccessStatusCode();
    }

    private static bool IsIdentifier(string part) => !string.IsNullOrEmpty(part) && part is not ("." or "..")
        && part.All(c => char.IsAsciiLetterOrDigit(c) || c is '_' or '-' or '.');

    private static bool IsRepository(string id) => id?.Split('/') is [var owner, var repo]
        && IsIdentifier(owner) && IsIdentifier(repo);

    private static IEnumerable<Entry> Files(Repository repo) =>
        (repo.Siblings ?? []).Where(f => f != null && IsModel(f.Rfilename));

    private static bool MatchesQuant(string path, string quant)
    {
        var name = Path.GetFileNameWithoutExtension(path);
        var start = name.Length - quant.Length;
        return name.EndsWith(quant, StringComparison.OrdinalIgnoreCase)
            && (start == 0 || name[start - 1] is '-' or '.' or '_');
    }

    private static bool IsModel(string path)
    {
        if (string.IsNullOrEmpty(path) || !path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)
            || path.Any(c => char.IsControl(c) || c is '\\' or ':' or '*' or '?' or '"' or '<' or '>' or '|')
            || path.Split('/').Any(p => p is "" or "." or ".." || p != p.Trim()))
            return false;
        var name = Path.GetFileNameWithoutExtension(path);
        return name.Length != 0 && !name.Contains("mmproj", StringComparison.OrdinalIgnoreCase)
            && !Regex.IsMatch(name, @"-\d+-of-\d+$|^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\.|$)",
                RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
    }
}
