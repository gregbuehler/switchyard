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

    public static string Choose(string[] models)
    {
        if (models.Length == 0)
            throw new ArgumentException("No models available. For a local run, supply a GGUF path or follow the README download instructions.");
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

    public static void List()
    {
        var paths = Paths();
        if (paths.Length == 0)
            Console.WriteLine("No GGUF files in ./models. See the README for Qwen3-0.6B and TinyStories downloads.");
        foreach (var path in paths)
            Console.WriteLine($"{Path.GetFileNameWithoutExtension(path),-32} {new FileInfo(path).Length / 1048576.0,9:F1} MiB");
    }

    public static void Inspect(string path)
    {
        using var file = new Gguf(path);
        var arch = file.Get<string>("general.architecture");
        var types = file.TensorTypes.Select(t => t switch { 0 => "F32", 8 => "Q8_0", 11 => "Q3_K", 12 => "Q4_K", 13 => "Q5_K", 14 => "Q6_K", _ => $"type {t}" });
        Console.WriteLine($"File          {path} ({new FileInfo(path).Length / 1048576.0:F1} MiB)");
        Console.WriteLine($"Architecture  {arch}");
        Console.WriteLine($"Layers        {file.Get(arch + ".block_count", 0u)}");
        Console.WriteLine($"Context       {file.Get(arch + ".context_length", 0u)} tokens");
        Console.WriteLine($"Tokenizer     {file.Get("tokenizer.ggml.model", "unknown")}");
        Console.WriteLine($"Weights       {string.Join(", ", types)}");
        try
        {
            var config = new DenseConfig(file);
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
