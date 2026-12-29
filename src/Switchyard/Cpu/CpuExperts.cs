namespace Switchyard;

internal sealed partial class TransformerModel
{
    // One reusable schedule per session. A tile owns consecutive positions
    // routed to the same CPU expert. GPU assignments never enter this queue.
    private sealed class ExpertSchedule(TransformerModel model)
    {
        // Keep two AVX2 octets on one worker for hot experts so the second
        // group reuses the first group's weight tile before it leaves cache.
        private const int MinimumPositions = 8;
        private readonly int positions = model.Cpu.Kernel == CpuKernel.Avx2 && model.Cpu.Quantize ? 16 : MinimumPositions;
        private readonly bool[] prepared = new bool[model.Cpu.BatchSize];
        private readonly CpuMatVec?[] inputs = new CpuMatVec[model.Cpu.BatchSize];
        private readonly Slot?[] slots = new Slot[checked(model.Cpu.BatchSize * model.expertsUsed)];
        private readonly Tile[] tiles = new Tile[checked(model.expertCount + model.Cpu.BatchSize * model.expertsUsed / MinimumPositions)];
        private int count, next, stripes;
        private bool dynamicRows;
        private CancellationToken cancellation;
        private Action<int>? runTiles, runGate, runDown;

        // Keep gate/up scratch separate for each active (token, rank) pair.
        // Down quantizes its own SiLU(gate)*up, never the shared input.
        private sealed class Slot(TransformerModel model, CpuMatVec input)
        {
            public readonly float[] Gate = new float[model.hiddenWidth];
            public readonly float[] Up = new float[model.hiddenWidth];
            public readonly CpuMatVec GateUp = new(input);
            public readonly CpuMatVec Down = new(model.Cpu, model.hiddenWidth, model.workers);
            public Memory<float> Output;
        }

        private sealed class Tile(int capacity)
        {
            public readonly Slot[] Slots = new Slot[capacity];
            public readonly CpuMatVec[] GateUp = new CpuMatVec[capacity];
            public readonly CpuMatVec[] Down = new CpuMatVec[capacity];
            public Expert Expert = null!;
            public int Length;

            public void ComputeGate(int first, int end)
            {
                GateUp[0].ExpertRows(0, first, end);
                GateUp[0].ExpertRows(1, first, end);
                for (var i = 0; i < Length; i++)
                {
                    var slot = Slots[i];
                    Activate(slot.Gate.AsSpan(first, end - first), slot.Up.AsSpan(first, end - first));
                }
            }

            public void PrepareDown()
            {
                for (var i = 0; i < Length; i++)
                {
                    var slot = Slots[i];
                    slot.Down.Prepare(slot.Gate, new CpuMatVec.Projection(Expert.Down, slot.Output));
                }
                CpuMatVec.BindExpertBatch(Down, Length);
            }
        }

        public void Run(Layer layer, ReadOnlySpan<Lane> tokens, ExpertGroups groups,
            CancellationToken token, Action? submit = null)
        {
            cancellation = token;
            count = 0;
            Array.Clear(prepared, 0, tokens.Length);
            var assignments = 0;
            foreach (var id in groups.Active)
            {
                var group = groups.For(id);
                var expert = layer.Experts[id];
                if (groups.OnDevice(expert, id))
                    continue;
                assignments += group.Length;
                while (!group.IsEmpty)
                {
                    token.ThrowIfCancellationRequested();
                    var tile = tiles[count++] ??= new Tile(positions);
                    tile.Expert = expert;
                    tile.Length = Math.Min(positions, group.Length);
                    for (var i = 0; i < tile.Length; i++)
                    {
                        var (position, rank) = group[i];
                        var lane = tokens[position];
                        var input = inputs[position] ??= new CpuMatVec(model.Cpu, model.width, model.workers);
                        var slot = slots[position * model.expertsUsed + rank] ??= new Slot(model, input);
                        slot.Output = lane.ExpertOutputs.AsMemory(rank * model.width, model.width);
                        slot.GateUp.PrepareExpert(lane.Normalized, new(expert.Gate, slot.Gate),
                            new(expert.Up, slot.Up), !prepared[position]);
                        prepared[position] = true;
                        tile.Slots[i] = slot;
                        tile.GateUp[i] = slot.GateUp;
                        tile.Down[i] = slot.Down;
                    }
                    group = group[tile.Length..];
                }
            }

            if (count == 0)
            {
                submit?.Invoke();
                return;
            }
            var team = model.workers;
            if (team.Count == 1 || 3L * assignments * model.width * model.hiddenWidth < 32768)
            {
                submit?.Invoke();
                for (var i = 0; i < count; i++)
                    ComputeTile(tiles[i]);
            }
            else if (model.Cpu.Kernel == CpuKernel.Neon
                ? count >= 4 * team.Count
                : count % team.Count == 0 || count >= 2 * team.Count)
            {
                // A whole tile fits on one worker. Start with the longest
                // groups to avoid leaving a long tail on uneven prompts.
                if (count != assignments)
                    Array.Sort(tiles, 0, count, ByLength);
                next = team.Count - 1;
                submit?.Invoke();
                team.Run(runTiles ??= ComputeTiles);
            }
            else
            {
                // Too few CPU experts to fill the team (e.g. partial GPU
                // residency). Split rows instead, synchronizing once between
                // all gate/up and all down products for the entire layer.
                for (var i = 0; i < count; i++)
                    CpuMatVec.BindExpertBatch(tiles[i].GateUp, tiles[i].Length);
                // Smaller jobs let workers take over from a delayed core.
                // Bound AVX2 decode jobs by the cost of each projection so
                // that tiny experts don't pay for a queue of single rows.
                stripes = team.Count;
                dynamicRows = model.Cpu.Kernel == CpuKernel.Neon;
                if (dynamicRows)
                    stripes = (team.Count * 8 + count - 1) / count;
                else if (tokens.Length == 1 && model.Cpu.Kernel == CpuKernel.Avx2 && model.Cpu.Quantize)
                {
                    var limit = (long)model.width * model.hiddenWidth / (12 * 1024);
                    var target = (team.Count * 32 + count - 1) / count;
                    stripes = Math.Max(team.Count, (int)Math.Min(limit, target));
                    dynamicRows = stripes > team.Count;
                }
                next = team.Count - 1;
                // Dynamic row jobs can absorb a delayed caller. With fixed
                // partitions, submit first so all cores start together.
                if (!dynamicRows)
                    submit?.Invoke();
                team.Run(runGate ??= GateRows, dynamicRows ? submit : null);
                for (var i = 0; i < count; i++)
                {
                    token.ThrowIfCancellationRequested();
                    tiles[i].PrepareDown();
                }
                next = team.Count - 1;
                team.Run(runDown ??= DownRows);
            }
            token.ThrowIfCancellationRequested();
        }

        private static readonly IComparer<Tile> ByLength =
            Comparer<Tile>.Create(static (a, b) => b.Length.CompareTo(a.Length));

        private void ComputeTiles(int worker)
        {
            for (var i = worker; i < count; i = Interlocked.Increment(ref next))
                ComputeTile(tiles[i]);
        }

        private void ComputeTile(Tile tile)
        {
            cancellation.ThrowIfCancellationRequested();
            CpuMatVec.BindExpertBatch(tile.GateUp, tile.Length);
            tile.ComputeGate(0, model.hiddenWidth);
            cancellation.ThrowIfCancellationRequested();
            tile.PrepareDown();
            tile.Down[0].ExpertRows(0, 0, model.width);
        }

        private void GateRows(int worker) => ComputeRows(worker, gate: true);
        private void DownRows(int worker) => ComputeRows(worker, gate: false);

        private void ComputeRows(int worker, bool gate)
        {
            var expert = tiles[0].Expert;
            var alignment = gate ? Math.Max(expert.Gate.RowGroup, expert.Up.RowGroup) : expert.Down.RowGroup;
            var rows = (gate ? model.hiddenWidth : model.width) / alignment;
            var parts = Math.Min(stripes, rows);
            for (var job = worker; job < count * parts;
                 job = dynamicRows ? Interlocked.Increment(ref next) : job + model.workers.Count)
            {
                cancellation.ThrowIfCancellationRequested();
                var (index, part) = Math.DivRem(job, parts);
                var first = (int)((long)rows * part / parts) * alignment;
                var end = (int)((long)rows * (part + 1) / parts) * alignment;
                if (gate)
                    tiles[index].ComputeGate(first, end);
                else
                    tiles[index].Down[0].ExpertRows(0, first, end);
            }
        }
    }
}
