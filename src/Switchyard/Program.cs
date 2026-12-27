using Switchyard;

const string usage = "Usage: Switchyard <model.gguf> <prompt> [max-new-tokens (default 24)]";

if (args is ["--help"] or ["-h"])
{
    Console.WriteLine(usage);
    return 0;
}

var count = 24;
if (args.Length is < 2 or > 3 ||
    (args.Length == 3 && (!int.TryParse(args[2], out count) || count <= 0)))
{
    Console.Error.WriteLine(usage);
    return 2;
}

try
{
    using var file = new Gguf(args[0]);
    var model = new LlamaModel(file);
    var prompt = model.Tokenizer.Encode(args[1]);
    var generated = model.Generate(prompt, count);
    Console.WriteLine(model.Tokenizer.Decode(generated));
    return 0;
}
catch (Exception error) when (error is IOException or UnauthorizedAccessException or
    InvalidDataException or NotSupportedException or ArgumentException or OverflowException or FormatException)
{
    Console.Error.WriteLine($"Switchyard: {error.Message}");
    return 1;
}
