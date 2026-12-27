using System.Diagnostics;
using Switchyard;

try
{
    return await MainAsync(args);
}
catch (OperationCanceledException)
{
    return 130;
}
catch (Exception error) when (error is IOException or UnauthorizedAccessException or InvalidDataException
    or NotSupportedException or ArgumentException or OverflowException or FormatException
    or HttpRequestException or System.Text.Json.JsonException)
{
    Console.Error.WriteLine($"Switchyard: {error.Message}");
    return 1;
}

static async Task<int> MainAsync(string[] args)
{
    if (args is [] or ["--help"] or ["-h"] or ["help"])
    {
        Console.WriteLine(Options.Help);
        return 0;
    }

    var remotes = new Remotes(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".switchyard"));
    if (args[0] == "remote")
    {
        remotes.Configure(args.AsSpan(1));
        return 0;
    }

    Options options;
    try
    {
        options = Options.Parse(args);
    }
    catch (ArgumentException error)
    {
        Console.Error.WriteLine($"Switchyard: {error.Message}\n{Options.Help}");
        return 2;
    }

    if (options.Command == "list")
    {
        ModelLibrary.List();
        return 0;
    }
    if (options.Command == "inspect")
    {
        ModelLibrary.Inspect(ModelLibrary.Resolve(options.Model!));
        return 0;
    }

    using var remote = options.Remote == null ? null : new RemoteClient(remotes.Resolve(options.Remote));
    if (options.Command is "status" or "top")
    {
        await remote!.Monitor(options.Command == "top", options.Json);
        return 0;
    }

    var name = options.Model ?? ModelLibrary.Choose(remote == null
        ? ModelLibrary.Names()
        : await remote.Models());
    DenseModel? model = null;
    if (remote == null)
    {
        var path = ModelLibrary.Resolve(name);
        if (options.Command is "plan" or "bench")
        {
            Benchmark.Run(path, options);
            return 0;
        }
        name = options.ModelId ?? Path.GetFileNameWithoutExtension(path);
        var showLoad = options.Command == "serve" || options.Stats ||
            (options.Prompt == null && !Console.IsInputRedirected);
        if (showLoad)
            Console.Error.WriteLine($"Loading {name} on CPU · {options.Cpu}");
        var timer = Stopwatch.StartNew();
        using var file = new Gguf(path);
        if (options.Thinking != null)
            QwenTurn.RequireTemplate(file);
        model = new DenseModel(file, cpu: options.Cpu);
        if (showLoad)
            Console.Error.WriteLine($"Loaded in {timer.Elapsed.TotalMilliseconds:F0} ms · {model.ContextLength} token context");
    }

    using var loadedModel = model;
    if (options.Command == "serve")
    {
        await Service.Run(model!, name, options.Port, options.Monitor);
        return 0;
    }

    var interactive = options.Prompt == null && !Console.IsInputRedirected;
    var stats = options.Stats;
    if (interactive)
        Console.Error.WriteLine($"{name} · Each prompt starts a new completion. Type /help for commands.");
    do
    {
        string? prompt;
        if (interactive)
        {
            Console.Error.Write("> ");
            prompt = Console.ReadLine();
            switch (prompt)
            {
                case null or "/exit": return 0;
                case "": continue;
                case "/help":
                    Console.Error.WriteLine("/info   /stats   /exit   Ctrl+C cancels the current completion.");
                    continue;
                case "/stats":
                    stats = !stats;
                    Console.Error.WriteLine(stats ? "Stats on" : "Stats off");
                    continue;
                case "/info":
                    Console.Error.WriteLine(remote == null ? $"{name} · {model!.Cpu} · {model.ContextLength} tokens" : $"{name} · {options.Remote}");
                    continue;
            }
        }
        else
        {
            prompt = options.Prompt ?? await Console.In.ReadToEndAsync();
            if (prompt.Length == 0 && options.Prompt == null)
                throw new ArgumentException("Supply a prompt or pipe text to run.");
        }

        using var cancel = new CancellationTokenSource();
        void Interrupt(object? _, ConsoleCancelEventArgs e)
        {
            e.Cancel = true;
            cancel.Cancel();
        }
        Console.CancelKeyPress += Interrupt;
        try
        {
            var timer = Stopwatch.StartNew();
            int count;
            QwenTurn? turn = null;
            double? firstAnswerMs = null;
            if (remote != null)
                count = await remote.Complete(name, prompt, options.Limit, Console.Out, cancel.Token);
            else
            {
                if (options.Thinking is { } thinking)
                {
                    turn = new QwenTurn();
                    prompt = QwenTurn.Render(prompt, thinking);
                }
                var session = model!.CreateSession(prompt, options.Limit, cancellation: cancel.Token,
                    legacy: options.Command == "legacy");
                session.Prefill(cancel.Token);
                while (session.FinishReason == null)
                {
                    var token = session.Decode(cancel.Token);
                    var text = turn?.Accept(token.Text, model.Tokenizer.IsEnd(token.Id)) ?? token.Text;
                    if (text.Length > 0)
                    {
                        firstAnswerMs ??= timer.Elapsed.TotalMilliseconds;
                        Console.Write(text);
                    }
                }
                if (turn != null && (session.FinishReason == "length" || turn.Unfinished))
                    Console.Error.WriteLine(turn.Unfinished ? "Stopped inside the thinking block." : "Reached the generation limit.");
                count = session.CompletionTokens;
            }
            Console.WriteLine();
            if (stats)
            {
                var first = firstAnswerMs is double ms ? $"{ms:F0} ms to first answer text" : "no answer text";
                var usage = turn == null ? "" : $" · {turn.ThinkingTokens} in thinking block · {first}";
                Console.Error.WriteLine($"{count} tokens{usage} · {timer.Elapsed.TotalMilliseconds:F0} ms including prompt");
            }
        }
        catch (OperationCanceledException) when (interactive && cancel.IsCancellationRequested)
        {
            Console.Error.WriteLine("\nCancelled.");
        }
        catch (Exception e) when (interactive && e is ContextLengthException or HttpRequestException)
        {
            Console.Error.WriteLine(e.Message);
        }
        finally
        {
            Console.CancelKeyPress -= Interrupt;
        }
    } while (interactive);
    return 0;
}
