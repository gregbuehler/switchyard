namespace Switchyard.Tests;

public class RollingRoutingTests
{
    [Fact]
    public void StartsWithAnExistingStaticPolicy()
    {
        int[] ids = [1, 3];
        var cold = Options.Parse(["bench", "model", "--cuda-placement", "rolling"]).Cuda!;
        Assert.Equal(CudaPlacement.Rolling, cold.Placement);
        Assert.Equal(CudaPlacementPlanner.Order(new CudaOptions(), ids, 3),
            CudaPlacementPlanner.Order(cold, ids, 3));
        var seeded = cold with { Calibration = new RoutingTrace(1, "router", ids, 3, 1, [[2, 4, 9], [5, 8, 2]]) };
        Assert.Equal(CudaPlacementPlanner.Order(seeded with { Placement = CudaPlacement.Balanced }, ids, 3),
            CudaPlacementPlanner.Order(seeded, ids, 3));
        Assert.Throws<ArgumentException>(() => Options.Parse(
            ["run", "model", "--remote", "host", "--cuda-placement", "rolling"]));
    }

    [Fact]
    public void SmoothedPlacementKeepsFractionalHitsAndReusesTheSameSeed()
    {
        var options = Options.Parse(["serve", "model", "--cuda-placement", "smoothed"]).Cuda!;
        Assert.Equal(CudaPlacement.Smoothed, options.Placement);
        Assert.Equal("smoothed", CudaPlacementPlanner.Name(options.Placement));
        var trace = new RoutingTrace(1, "router", [0], 3, 1, [[1, 5, 3]]);
        Assert.Equal(CudaPlacementPlanner.Order(options with { Placement = CudaPlacement.Balanced, Calibration = trace }, [0], 3),
            CudaPlacementPlanner.Order(options with { Calibration = trace }, [0], 3));
        var tracker = new RollingRouting(1, 3, smoothed: true);
        static bool Resident(int _, int id) => id == 0;
        // Two equal challengers with four hits each are below threshold.
        // Both retain 3.5 hits. Four more yield 7.5 hits in fixed point.
        for (var i = 0; i < 2 * RollingRouting.SmoothedInterval; i++)
        {
            tracker.Observe(0, [new ExpertChoice(i % 2 + 1, 1)]);
            var moves = tracker.Advance(Resident, [1024]);
            if (i < 2 * RollingRouting.SmoothedInterval - 1)
                Assert.True(moves.IsEmpty);
            else
            {
                Assert.Equal(1, moves.Length);
                Assert.Equal((0, 2), (moves[0].Outgoing, moves[0].Incoming));
                Assert.Equal(7 * 256 + 128, moves[0].Gain);
            }
        }
    }

    [Fact]
    public void RanksByGainWithinEachLayerAndIgnoresCloseCalls()
    {
        var tracker = new RollingRouting(4, 3);
        var costs = new long[] { 100, 200, 300, 400 };
        // Resident slots differ by layer. Compare a tie, a narrow lead,
        // a large gain and a larger gain.
        static bool Resident(int layer, int expert) => expert == layer % 3;
        for (var i = 0; i < RollingRouting.Interval; i++)
        {
            for (var layer = 0; layer < 4; layer++)
                tracker.Observe(layer, [new ExpertChoice((layer + (i < 8 + layer * 2 ? 1 : 0)) % 3, 1)]);
            var changes = tracker.Advance(Resident, costs);
            if (i < RollingRouting.Interval - 1)
                Assert.True(changes.IsEmpty);
            else
                Assert.Equal([new RollingRouting.Swap(3, 0, 1, 12), new RollingRouting.Swap(2, 2, 0, 8)],
                    changes.ToArray());
        }
        Assert.True(tracker.Advance(Resident, costs).IsEmpty);
    }

    [Fact]
    public void LimitsBothNumberAndSizeOfExchanges()
    {
        const int layers = 12;
        static bool Resident(int _, int expert) => expert == 0;
        foreach (var (bytes, limit) in new[] { (1L, 8), (8L << 20, 3), (40L << 20, 1) })
        {
            var costs = Enumerable.Repeat(bytes, layers).ToArray();
            var tracker = new RollingRouting(layers, 2);
            var seen = new HashSet<int>();
            for (var step = 1; step < 2 * RollingRouting.Interval; step++)
            {
                for (var layer = 0; layer < layers; layer++)
                    tracker.Observe(layer, [new ExpertChoice(1, 1)]);
                var moves = tracker.Advance(Resident, costs);
                Assert.InRange(moves.Length, 0, limit);
                if (step == RollingRouting.Interval)
                    Assert.Equal(limit, moves.Length);
                foreach (var move in moves)
                {
                    Assert.True(seen.Add(move.Layer));
                    Assert.Equal((0, 1), (move.Outgoing, move.Incoming));
                }
            }
            Assert.Equal(layers, seen.Count);
        }
    }

    [Fact]
    public void DecaysHistoryAndTracksAChangeInDemand()
    {
        var tracker = new RollingRouting(1, 2);
        int resident = 0;
        var changes = new List<int>();
        for (var step = 0; step < 2 * RollingRouting.Interval; step++)
        {
            tracker.Observe(0, [new ExpertChoice(step < RollingRouting.Interval ? 1 : 0, 1)]);
            foreach (var change in tracker.Advance((_, id) => id == resident, [1024L]))
            {
                Assert.Equal(resident, change.Outgoing);
                changes.Add(resident = change.Incoming);
            }
        }
        Assert.Equal([1, 0], changes);
    }

    [Fact]
    public void WindowDeltasExcludeWarmupAndHandlePartialWindows()
    {
        var profile = new DecodeProfile();
        long count = 100;
        profile.TrackDevice(() => new DecodeProfile.DeviceTotals(count, 3 * count,
            5 * count, 1024 * count, 2 * count, 2.5 * count, count, 4 * count, count, 2 * count, 0.5 * count));
        for (var step = 1; step <= 67; step++)
        {
            count++;
            profile.Step(step, step == 67);
        }
        Assert.Equal(2, profile.Windows.Count);
        var first = profile.Windows[0];
        Assert.Equal(61, first.P95Ms);
        Assert.Equal(64, first.MaxMs);
        Assert.Equal(25, first.Device.Coverage);
        Assert.Equal(new DecodeProfile.DeviceTotals(64, 192, 320, 65536, 128, 160, 64, 256, 64, 128, 32), first.Device);
        var last = profile.Windows[1];
        Assert.Equal(67, last.P95Ms);
        Assert.Equal(67, last.MaxMs);
        Assert.Equal(new DecodeProfile.DeviceTotals(3, 9, 15, 3072, 6, 7.5, 3, 12, 3, 6, 1.5), last.Device);
    }
}
