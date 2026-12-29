namespace Switchyard.Tests;

// A made-up architecture deliberately combines a different tensor name,
// split-half RoPE without Q/K normalization and a SentencePiece chat adapter.
public sealed class ArchitectureTests : IDisposable
{
    private readonly string path = Path.GetTempFileName();

    public ArchitectureTests()
    {
        using var output = File.Create(path);
        TestModel.Write(output, architecture: "fixture", query: "query");
    }

    public void Dispose() => File.Delete(path);

    private static ModelArchitecture Fixture => new("fixture",
        new(RotaryLayout.SplitHalf, false, HeadDimensions.InferFromWidth), FeedForwardKind.Dense,
        new("llama", null, file => new ModelText(new LlamaTokenizer(file), new PlainChat())))
    {
        BindLayer = (config, id) =>
        {
            var layer = LayerTensors.Standard(config, id);
            return layer with { Query = layer.Query with { Name = $"blk.{id}.query.weight" } };
        }
    };

    [Fact]
    public void RegistrationIsScopedToOneLoaderAndHasNoFamilyFallback()
    {
        using var custom = new Gguf(path, catalog: new ModelCatalog(Fixture));
        Assert.Equal("fixture", custom.Config.Architecture.Id);
        using var ordinary = new Gguf(path);
        Assert.Equal("fixture", ordinary.ArchitectureId);
        Assert.Contains("fixture", Assert.Throws<NotSupportedException>(() => ordinary.Config).Message);
        Assert.Throws<NotSupportedException>(() => new TransformerModel(ordinary));
        Assert.Throws<ArgumentException>(() => new ModelCatalog(Fixture, Fixture));
    }

    [Fact]
    public void LayoutDrivesPlanningLoadingChatAndCudaPreview()
    {
        using var file = new Gguf(path, catalog: new ModelCatalog(Fixture));
        var config = file.Config;
        var plan = LayerPlan.Create(config.Depth);
        var cpu = new CpuOptions(threads: 1);
        Assert.Equal((2 * 262 * 4 + 3 * 4 + 7 * 16) * sizeof(float), config.WeightBytes(file, plan, cpu));
        var preview = CudaPlacementPreview.Create(file, config, plan, cpu, new(WeightLimit: 8192));
        Assert.Equal(4352 + 7 * 256, preview.SharedBytes);
        Assert.Throws<ArgumentException>(() => CudaBackend.KvReservation(new(KvTokens: 8), config, plan, cpu));

        using var model = new TransformerModel(file, cpu: cpu);
        Assert.True(model.SupportsChat);
        Assert.Equal(Sampling.Greedy, model.ChatSampling(new(), false));
        Assert.False(model.CanCacheAnswers);
        var messages = new[] { new ChatMessage("user", "A") };
        var session = model.CreateChat(messages, default, new(Temperature: 0), 2);
        session.Prefill(default);
        Assert.Equal((260, "B"), session.Decode(default));
        Assert.Equal((2, ""), session.Decode(default));
        Assert.Equal("stop", session.FinishReason);
        Assert.Equal(1, session.Turn!.AnswerTokens);
        Assert.Throws<ArgumentException>(() => model.CreateChat(messages, default, new(), format: "integer"));
        Assert.Throws<ArgumentException>(() => model.CreateChat(messages, new(true), new()));
        Assert.Throws<NotSupportedException>(() => model.CreateChat(messages, default, new(), tools: [new("example", null, default)]));
    }

    [Fact]
    public void IncompatibleTokenizerAndTensorNamesFailBeforeExecution()
    {
        var incompatible = Fixture with { Text = QwenArchitecture.Dense.Text };
        using var wrongText = new Gguf(path, catalog: new ModelCatalog(incompatible));
        Assert.Throws<NotSupportedException>(() => wrongText.Config);
        var wrongLayout = Fixture with { BindLayer = LayerTensors.Standard };
        using var file = new Gguf(path, catalog: new ModelCatalog(wrongLayout));
        Assert.Throws<InvalidDataException>(() => file.Config.WeightBytes(file, LayerPlan.Create(1), new CpuOptions()));
        Assert.Throws<InvalidDataException>(() => new TransformerModel(file));
    }

    private sealed class PlainChat : IChatTemplate
    {
        public SamplingDefaults Defaults(bool thinking) => new(0, 0, 1);
        public bool SupportsThinking => false;
        public bool SupportsTools => false;
        public bool CanCacheAnswers => false;
        public string Render(IReadOnlyList<ChatMessage> messages, bool thinking, ToolDefinition[]? tools) => messages.Single().Content;
        public IChatTurn Start(int? thinkingLimit, ToolDefinition[]? tools, bool parallelToolCalls, bool thinking = false) => new PlainTurn();
    }

    private sealed class PlainTurn : IChatTurn
    {
        public int AnswerTokens { get; private set; }
        public int ThinkingTokens => 0;
        public bool Unfinished => false;
        public bool Capped => false;
        public ToolCall[] ToolCalls => [];
        public bool TryClose(int remaining, out int token)
        {
            token = default;
            return false;
        }
        public string Accept(string text, bool eos, string? finish)
        {
            if (!eos) AnswerTokens++;
            return text;
        }
    }
}
