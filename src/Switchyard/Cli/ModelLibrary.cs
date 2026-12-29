namespace Switchyard;

internal static class ModelLibrary
{
    private static string[] Paths() => Directory.Exists("models")
        ? Directory.EnumerateFiles("models").Where(path => path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
            .Order(StringComparer.Ordinal).ToArray()
        : [];

    public static string[] Names() => Paths().Select(path => Path.GetFileNameWithoutExtension(path)).ToArray();

    public static string Resolve(string name)
    {
        if (File.Exists(name))
            return name;
        var matches = Paths().Where(path =>
            Path.GetFileNameWithoutExtension(path).Equals(name, StringComparison.OrdinalIgnoreCase)
            || Path.GetFileName(path).Equals(name, StringComparison.OrdinalIgnoreCase)).ToArray();
        return matches.Length switch
        {
            1 => matches[0],
            0 => throw new FileNotFoundException($"Model '{name}' not found. Use a path or a name from 'switchyard list'."),
            _ => throw new ArgumentException($"Ambiguous model '{name}'. Use a path.")
        };
    }

    // Keep the established benchmark fixture when installed. Other model
    // libraries use the same single-model selection or picker as run.
    public static string ChooseBenchmark(string[] models)
    {
        const string reference = "Qwen3-0.6B-Q8_0";
        return models.FirstOrDefault(name => name.Equals(reference, StringComparison.OrdinalIgnoreCase)) ?? Choose(models);
    }

    public static string Choose(string[] models)
    {
        if (models.Length == 0)
            throw new ArgumentException("No models available. For a local run, supply a GGUF path or use 'switchyard search' and 'switchyard pull'.");
        if (models.Length == 1)
            return models[0];
        if (Console.IsInputRedirected)
            throw new ArgumentException("Specify a model when several are available and input is piped.");
        for (var i = 0; i < models.Length; i++)
            Console.Error.WriteLine($"  {i + 1}. {models[i]}");
        Console.Error.Write("Choose a model number: ");
        return int.TryParse(Console.ReadLine(), out var index) && index > 0 && index <= models.Length
            ? models[index - 1] : throw new ArgumentException("Invalid selection.");
    }

    private static string Size(string path)
    {
        var file = new FileInfo(path);
        if (file.LinkTarget != null && file.ResolveLinkTarget(returnFinalTarget: true) is FileInfo target)
            file = target;
        return file.Exists ? $"{file.Length / 1048576.0:F1} MiB" : "unavailable";
    }

    public static void List()
    {
        var paths = Paths();
        if (paths.Length == 0)
            Console.WriteLine("No GGUF files in ./models. Supply a local path or try 'switchyard search Qwen3-0.6B'.");
        foreach (var path in paths)
            Console.WriteLine($"{Path.GetFileNameWithoutExtension(path),-32} {Size(path),13}");
    }

    public static void Inspect(string path)
    {
        using var file = new Gguf(path);
        var arch = file.ArchitectureId;
        var types = file.TensorTypes.Select(t => t switch
        {
            0 => "F32",
            1 => "F16",
            2 => "Q4_0",
            3 => "Q4_1",
            8 => "Q8_0",
            10 => "Q2_K",
            11 => "Q3_K",
            12 => "Q4_K",
            13 => "Q5_K",
            14 => "Q6_K",
            20 => "IQ4_NL",
            23 => "IQ4_XS",
            30 => "BF16",
            40 => "NVFP4",
            _ => $"type {t}"
        });
        Console.WriteLine($"File          {path} ({Size(path)})");
        Console.WriteLine($"Architecture  {arch}");
        Console.WriteLine($"Layers        {file.Get(arch + ".block_count", 0u)}");
        Console.WriteLine($"Context       {file.Get(arch + ".context_length", 0u)} tokens");
        Console.WriteLine($"Tokenizer     {file.Get("tokenizer.ggml.model", "unknown")}");
        Console.WriteLine($"Weights       {string.Join(", ", types)}");
        try
        {
            var config = file.Config;
            var layout = config.Architecture.Attention;
            var text = file.Text;
            var chat = text.Chat;
            Console.WriteLine($"RoPE          {layout.Rotary} · Q/K normalization {layout.NormalizeHeads}");
            Console.WriteLine($"Interface     {(chat == null ? "raw completion" : "chat and raw completion")} · thinking {chat?.SupportsThinking == true} · tools {chat?.SupportsTools == true}");
            if (file.Map is { } map)
                Console.WriteLine($"Packed map    {map.Id} · donor layers {string.Join(", ", map.DonorLayers)}");
            if (config.ExpertCount > 0)
                Console.WriteLine($"Experts       {config.ExpertsUsed} of {config.ExpertCount} per token per layer · {config.Hidden} hidden");
            Console.WriteLine($"Attention     {config.Heads} query / {config.KvHeads} KV heads × {config.HeadWidth}");
        }
        catch (NotSupportedException error)
        {
            Console.WriteLine($"Unsupported   {error.Message}");
        }
    }
}
