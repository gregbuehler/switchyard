using System.Diagnostics;
using System.Text;
using System.Text.Json;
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
    if (args is ["--version"])
    {
        Console.WriteLine($"Switchyard {typeof(Options).Assembly.GetName().Version!.ToString(3)}");
        return 0;
    }
    if (args is [] or ["--help"] or ["-h"] or ["help"])
    {
        Console.WriteLine(Options.Help);
        return 0;
    }

    if (args[0] is "search" or "pull")
        return await HuggingFace.RunAsync(args);

    var settings = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".switchyard");
    var remotes = new Remotes(settings);
    if (args[0] == "compare")
    {
        if (args.Length != 3)
            throw new ArgumentException("Use switchyard compare <baseline.json> <candidate.json>.");
        return AnswerComparison.Compare(File.ReadAllText(args[1]), File.ReadAllText(args[2]), Console.Out) ? 0 : 3;
    }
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

    var name = options.Model ?? (options.Command == "bench"
        ? ModelLibrary.ChooseBenchmark(ModelLibrary.Names())
        : ModelLibrary.Choose(remote == null ? ModelLibrary.Names() : await remote.Models()));
    TransformerModel? model = null;
    OutputSchema? schema = null;
    if (remote == null)
    {
        var path = ModelLibrary.Resolve(name);
        if (options.Command == "tune")
        {
            TransformerModel.Tune(path, options, Path.Combine(settings, "tuning"));
            return 0;
        }
        if (options.JsonSchema != null)
        {
            using var input = File.OpenRead(options.JsonSchema);
            if (input.Length > 32768)
                throw OutputSchema.Invalid("Schema file exceeds 32 KiB.");
            using var document = JsonDocument.Parse(input);
            schema = OutputSchema.Compile(document.RootElement);
        }
        if (options.Tuned)
        {
            options.ApplyTuning(TuningProfile.Load(Path.Combine(settings, "tuning"), TuningKey.Create(path, options.Cuda)));
            Console.Error.WriteLine($"Tuned         {options.Cpu}");
        }
        if (options.Command == "pack")
        {
            using var sources = new Gguf(path, options.ExpertMap);
            sources.Pack(options.Output!);
            Console.WriteLine($"Packed {sources.Map!.Id} · {new FileInfo(options.Output!).Length} bytes · {options.Output}");
            return 0;
        }
        if (options.Command is "plan" or "bench")
        {
            Benchmark.Run(path, options);
            return 0;
        }
        name = options.ModelId ?? Path.GetFileNameWithoutExtension(path);
        var showLoad = options.Command == "serve" || options.Stats ||
            (options.Prompt == null && !Console.IsInputRedirected);
        if (showLoad)
            Console.Error.WriteLine($"Loading {name} on {(options.Cuda == null ? "CPU" : "CPU + CUDA")} · {options.Cpu}");
        var timer = Stopwatch.StartNew();
        using var file = new Gguf(path, options.ExpertMap);
        if (file.Map is { } map)
        {
            name = $"{name}-{map.Id}";
            if (showLoad)
                Console.Error.WriteLine($"Expert map    {name} · donor layers {string.Join(", ", map.DonorLayers)}");
        }
        if (options.Chat)
            file.Text.RequireChat();
        if (options.Lookup && file.Config.Hybrid)
            throw new NotSupportedException("History lookup requires a target with KV rollback and no recurrent state.");
        var cuda = options.Cuda;
        if (cuda != null && cuda.Placement != CudaPlacement.RoundRobin)
        {
            var config = file.Config;
            cuda = RoutingTrace.Configure(options, file, config, LayerPlan.Create(config.Depth)).Cuda;
            if (showLoad)
                Console.Error.WriteLine($"Expert placement · {CudaPlacementPlanner.Name(cuda!.Placement)}");
        }
        model = new TransformerModel(file, cpu: options.Cpu, cuda: cuda);
        if (showLoad && model.Cuda != null)
            Console.Error.WriteLine(model.Cuda);
        if (showLoad)
            Console.Error.WriteLine($"Loaded in {timer.Elapsed.TotalMilliseconds:F0} ms · {model.ContextLength} token context");
    }

    using var loadedModel = model;
    if (options.Command == "serve")
    {
        await Service.Run(model!, name, options.Port, options.Monitor,
            options.CacheTokens(model!.KvBytesPerToken, model.ContextLength), options.PromptCacheEntries,
            options.CacheContinuations, queueSize: options.QueueSize);
        return 0;
    }

    var interactive = options.Prompt == null && !Console.IsInputRedirected;
    var chatLoop = interactive && options.Chat;
    var cache = model?.CreatePromptCache(options.CacheTokens(model.KvBytesPerToken, model.ContextLength, chatLoop && model.SupportsPromptCache),
        options.PromptCacheEntries, options.CacheContinuations);
    var cacheKey = chatLoop && remote != null ? Guid.NewGuid().ToString("N") : null;
    var history = new List<ChatMessage>();
    var stats = options.Stats;
    if (interactive)
    {
        var mode = options.Chat ? "Chat history on. Use /clear to reset." : "Each prompt starts a new completion.";
        Console.Error.WriteLine($"{name} · {mode} Type /help for commands.");
    }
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
                case "/clear" when options.Chat:
                    history.Clear();
                    cache?.Clear();
                    if (cacheKey != null)
                        cacheKey = Guid.NewGuid().ToString("N");
                    Console.Error.WriteLine("Chat cleared.");
                    continue;
                case "/help":
                    if (options.Chat)
                        Console.Error.WriteLine("/clear  Forget previous turns.");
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
            int? thinkingTokens, cachedTokens;
            string reason;
            var unfinished = false;
            var answer = interactive && options.Chat ? new StringBuilder() : null;
            double? firstAnswerMs = null;
            void Write(string text)
            {
                if (text.Length == 0)
                    return;
                firstAnswerMs ??= timer.Elapsed.TotalMilliseconds;
                answer?.Append(text);
                Console.Write(text);
            }
            var user = new ChatMessage("user", prompt);
            ChatMessage[] messages = [.. history, user];
            if (remote != null)
                (count, thinkingTokens, cachedTokens, reason) = await remote.Complete(name, messages, options.Limit, options.Sampling,
                    options.Chat && options.Thinking == null ? new Reasoning(false) : options.Reasoning, Write, cancel.Token, cacheKey);
            else
            {
                var session = options.Chat
                    ? model!.CreateChat(messages, options.Reasoning, options.Sampling, options.Limit,
                        cancellation: cancel.Token, format: options.AnswerFormat, schema: schema)
                    : model!.CreateSession(prompt, options.Limit, cancellation: cancel.Token,
                        legacy: options.Command == "legacy", sampling: options.Sampling.Resolve());
                if (options.Lookup)
                {
                    var result = SpeculativeDecoding.Generate(session, null, options.DraftTokens, cancel.Token,
                        options.AdaptiveLookup, Write);
                    if (stats)
                        Console.Error.WriteLine($"Lookup        {result.Accepted}/{result.Proposed} accepted · {result.Skipped} skipped · {result.Rounds} rounds");
                }
                else
                {
                    session.Prefill(cancel.Token, cache);
                    while (session.FinishReason == null)
                        Write(session.Decode(cancel.Token).Text);
                }
                cachedTokens = cache == null ? null : session.CachedTokens;
                count = session.CompletionTokens;
                reason = session.FinishReason ?? throw new InvalidOperationException("Generation did not finish.");
                thinkingTokens = session.Turn?.ThinkingTokens;
                unfinished = session.Turn?.Unfinished == true;
            }
            Console.WriteLine();
            if (thinkingTokens != null && (reason == "length" || unfinished))
                Console.Error.WriteLine(unfinished ? "Stopped inside the thinking block." : "Reached the generation limit.");
            if (answer is { Length: > 0 } && !unfinished && reason == "stop")
            {
                history.Add(user);
                history.Add(new ChatMessage("assistant", answer.ToString()));
            }
            if (stats)
            {
                var first = firstAnswerMs is double ms ? $"{ms:F0} ms to first answer text" : "no answer text";
                var usage = thinkingTokens == null ? "" : $" · {thinkingTokens} in thinking block · {first}";
                if (cachedTokens != null)
                    usage += $" · {cachedTokens} prompt tokens cached";
                Console.Error.WriteLine($"{count} tokens{usage} · {timer.Elapsed.TotalMilliseconds:F0} ms including prompt");
            }
        }
        catch (OperationCanceledException) when (interactive && cancel.IsCancellationRequested)
        {
            Console.Error.WriteLine("\nCancelled.");
        }
        catch (Exception e) when (interactive && e is ArgumentException or HttpRequestException)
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
