namespace Switchyard;

internal sealed partial class DenseModel
{
    // One reusable schedule per session. A tile owns consecutive positions
    // routed to the same CPU expert. GPU assignments never enter this queue.
    private sealed class ExpertSchedule(DenseModel model)
    {
        private const int Positions = 8;
        private readonly bool[] prepared = new bool[model.Cpu.BatchSize];
        private readonly CpuMatVec?[] inputs = new CpuMatVec[model.Cpu.BatchSize];
        private readonly Slot?[] slots = new Slot[checked(model.Cpu.BatchSize * model.expertsUsed)];
        private readonly Tile[] tiles = new Tile[checked(model.expertCount + model.Cpu.BatchSize * model.expertsUsed / Positions)];
        private int count, next, stripes;
        private CancellationToken cancellation;
        private Action<int>? runTiles, runGate, runDown;

        // Keep gate/up scratch separate for each active (token, rank) pair.
        // Down quantizes its own SiLU(gate)*up, never the shared input.
        private sealed class Slot(DenseModel model, CpuMatVec input)
        {
            public readonly float[] Gate = new float[model.hiddenWidth];
            public readonly float[] Up = new float[model.hiddenWidth];
            public readonly CpuMatVec GateUp = new(input);
            public readonly CpuMatVec Down = new(model.Cpu, model.hiddenWidth, model.workers);
            public Memory<float> Output;
        }

        private sealed class Tile
        {
            public readonly Slot[] Slots = new Slot[Positions];
            public readonly CpuMatVec[] GateUp = new CpuMatVec[Positions];
            public readonly CpuMatVec[] Down = new CpuMatVec[Positions];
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

        public void Run(Layer layer, ReadOnlySpan<Lane> tokens, ExpertGroups groups, CancellationToken token)
        {
            cancellation = token;
            count = 0;
            Array.Clear(prepared, 0, tokens.Length);
            var assignments = 0;
            for (var id = 0; id < layer.Experts.Length; id++)
            {
                var group = groups.For(id);
                var expert = layer.Experts[id];
                if (group.IsEmpty || expert.Resident)
                    continue;
                assignments += group.Length;
                while (!group.IsEmpty)
                {
                    token.ThrowIfCancellationRequested();
                    var tile = tiles[count++] ??= new Tile();
                    tile.Expert = expert;
                    tile.Length = Math.Min(Positions, group.Length);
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
                return;
            var team = model.workers;
            if (team.Count == 1 || 3L * assignments * model.width * model.hiddenWidth < 32768)
            {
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
                team.Run(runTiles ??= ComputeTiles);
            }
            else
            {
                // Too few CPU experts to fill the team (e.g. partial GPU
                // residency). Split rows instead, synchronizing once between
                // all gate/up and all down products for the entire layer.
                for (var i = 0; i < count; i++)
                    CpuMatVec.BindExpertBatch(tiles[i].GateUp, tiles[i].Length);
                // On asymmetric ARM CPUs small row jobs let faster cores
                // pick up extra work. Equal stripes avoid atomics elsewhere.
                stripes = model.Cpu.Kernel == CpuKernel.Neon
                    ? (team.Count * 8 + count - 1) / count : team.Count;
                next = team.Count - 1;
                team.Run(runGate ??= GateRows);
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
            var dynamicRows = model.Cpu.Kernel == CpuKernel.Neon;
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
