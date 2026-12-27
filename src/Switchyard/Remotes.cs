using System.Text.Json;

namespace Switchyard;

internal sealed class Remotes(string directory)
{
    private readonly string path = Path.Combine(directory, "remotes.json");

    private Dictionary<string, string> Load() => File.Exists(path)
        ? JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(path))
            ?? throw new InvalidDataException($"Invalid remote list in {path}.")
        : [];

    private static Uri Parse(string address)
    {
        if (Uri.TryCreate(address.TrimEnd('/') + "/", UriKind.Absolute, out var uri)
            && uri.Query == "" && uri.Fragment == "")
        {
            if (uri.Scheme is "http" or "https" && uri.UserInfo == "")
                return uri;
            if (uri.Scheme == "ssh+http" && uri.AbsolutePath == "/" && uri.Port > 0 &&
                uri.Host.Length > 0 && uri.Host[0] != '-' && uri.HostNameType != UriHostNameType.Basic &&
                uri.UserInfo.All(c => char.IsAsciiLetterOrDigit(c) || c is '_' or '-' or '.') &&
                !uri.UserInfo.StartsWith('-'))
                return uri;
        }
        throw new ArgumentException("Use a service root such as http://127.0.0.1:8080 or ssh+http://user@host:8080.");
    }

    public Uri Resolve(string target)
    {
        if (target.Contains("://", StringComparison.Ordinal))
            return Parse(target);
        return Load().TryGetValue(target, out var url)
            ? Parse(url) : throw new ArgumentException($"Unknown remote '{target}'. Use 'remote add' or supply a URL.");
    }

    public void Configure(ReadOnlySpan<string> args)
    {
        var entries = Load();
        switch (args)
        {
            case ["list"]:
                foreach (var (name, url) in entries.OrderBy(x => x.Key))
                    Console.WriteLine($"{name}  {url}");
                return;
            case ["add", var name, var url] when name.Length > 0 && name.All(c => char.IsAsciiLetterOrDigit(c) || c is '-' or '_' or '.'):
                if (!entries.TryAdd(name, Parse(url).AbsoluteUri))
                    throw new ArgumentException($"Remote '{name}' already exists.");
                break;
            case ["remove", var key]:
                if (!entries.Remove(key))
                    throw new ArgumentException($"Unknown remote '{key}'.");
                break;
            default:
                throw new ArgumentException("Use remote add <name> <URL>, remote list or remote remove <name>.");
        }

        Directory.CreateDirectory(directory);
        var temp = Path.Combine(directory, Path.GetRandomFileName());
        try
        {
            File.WriteAllText(temp, JsonSerializer.Serialize(entries));
            File.Move(temp, path, overwrite: true);
        }
        finally
        {
            File.Delete(temp);
        }
    }
}
