namespace Switchyard.Tests;

public class PredictiveRoutingTests
{
    [Fact]
    public void ParsesOptionalSeedAndUsesRollingInitialPlacement()
    {
        int[] ids = [0, 2];
        var options = Options.Parse(["bench", "model", "--cuda-placement", "prefetch"]).Cuda!;
        Assert.Equal(CudaPlacement.Prefetch, options.Placement);
        Assert.Equal("prefetch", CudaPlacementPlanner.Name(options.Placement));
        Assert.Equal(CudaPlacementPlanner.Order(new CudaOptions(), ids, 3),
            CudaPlacementPlanner.Order(options, ids, 3));
        var seeded = options with { Calibration = new RoutingTrace(1, "router", ids, 3, 1, [[2, 4, 9], [5, 8, 2]]) };
        Assert.Equal(CudaPlacementPlanner.Order(seeded with { Placement = CudaPlacement.Balanced }, ids, 3),
            CudaPlacementPlanner.Order(seeded, ids, 3));
        Assert.Throws<ArgumentException>(() => Options.Parse(
            ["run", "model", "--remote", "host", "--cuda-placement", "prefetch"]));
    }

    [Fact]
    public void PredictsRepeatedRoutesAndCountsOnlyUploadedPredictionsOnce()
    {
        var outcomes = new List<bool>();
        var tracker = new PredictiveRouting(3, 3, outcomes.Add);
        static bool Resident(int layer, int id) => id == layer;
        for (var i = 0; i < 4; i++)
        {
            for (var layer = 0; layer < 3; layer++)
                tracker.Observe(layer, [new ExpertChoice((layer + 1) % 3, 1)]);
            var moves = tracker.Advance(Resident, [1, 1, 1]);
            if (i < 3)
                Assert.True(moves.IsEmpty);
            else
            {
                Assert.Equal(3, moves.Length);
                Assert.Equal(new RollingRouting.Swap(0, 0, 1, 4), moves[0]);
                tracker.Uploaded(moves[0]);
                tracker.Uploaded(moves[1]);
            }
        }
        for (var i = 0; i < 2; i++)
            for (var layer = 0; layer < 3; layer++)
                tracker.Observe(layer, [new ExpertChoice(1, 1)]);
        Assert.Equal([true, false], outcomes);
    }

    [Fact]
    public void ProtectsRecentResidentsAndForgetsStaleRoutes()
    {
        var tracker = new PredictiveRouting(1, 3, _ => Assert.Fail());
        static bool Resident(int _, int id) => id == 0;
        for (var i = 0; i < 32; i++)
            tracker.Observe(0, [new ExpertChoice(1, 1)]);
        tracker.Observe(0, [new ExpertChoice(0, 1)]);
        for (var i = 0; i < 3; i++)
        {
            tracker.Observe(0, [new ExpertChoice(1, 1)]);
            Assert.True(tracker.Advance(Resident, [1]).IsEmpty);
        }
        tracker.Observe(0, [new ExpertChoice(1, 1)]);
        Assert.Equal(1, tracker.Advance(Resident, [1])[0].Incoming);
        for (var i = 0; i < 32; i++)
            tracker.Observe(0, [new ExpertChoice(2, 1)]);
        Assert.Equal(new RollingRouting.Swap(0, 0, 2, 32), tracker.Advance(Resident, [1])[0]);
        Assert.True(tracker.Advance((_, _) => true, [1]).IsEmpty);
        Assert.True(tracker.Advance((_, _) => false, [1]).IsEmpty);
    }

    [Fact]
    public void EnforcesHardTransferLimitsIncludingOversizedAndMixedLayers()
    {
        var tracker = new PredictiveRouting(12, 2, _ => Assert.Fail());
        for (var step = 0; step < 4; step++)
            for (var layer = 0; layer < 12; layer++)
                tracker.Observe(layer, [new ExpertChoice(1, 1)]);
        static bool Resident(int _, int id) => id == 0;
        var sizes = Enumerable.Repeat(1L, 12).ToArray();
        Assert.Equal(RollingRouting.MaxSwaps, tracker.Advance(Resident, sizes).Length);
        Array.Fill(sizes, 25L << 20);
        Assert.True(tracker.Advance(Resident, sizes).IsEmpty);
        sizes[0] = 20L << 20;
        sizes[1] = 5L << 20;
        sizes[2] = 4L << 20;
        var moves = tracker.Advance(Resident, sizes);
        Assert.Equal([0, 2], moves.ToArray().Select(m => m.Layer));
    }
}
