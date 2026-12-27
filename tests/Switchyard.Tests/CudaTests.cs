namespace Switchyard.Tests;

public class CudaTests
{
    private sealed class CudaFactAttribute : FactAttribute
    {
        public CudaFactAttribute()
        {
            if (Environment.GetEnvironmentVariable("SWITCHYARD_TEST_CUDA") != "1")
                Skip = "Set SWITCHYARD_TEST_CUDA=1 on a CUDA host.";
        }
    }

    [CudaFact]
    public void MatricesMatchAcrossActivationTypes() => CudaProbe.CheckProjections();

    [CudaFact]
    public void PartialExpertPlacementPreservesOutput()
    {
        var path = Path.GetTempFileName();
        try { CudaProbe.CheckHybrid(path); }
        finally { File.Delete(path); }
    }

    [Fact]
    public void CudaIsLocalAndExplicit()
    {
        Assert.Null(Options.Parse(["run", "file"]).Cuda);
        var options = Options.Parse(["serve", "file", "--cuda-mib", "512", "--cuda-device", "2", "--cuda"]);
        Assert.Equal(new CudaOptions(2, 512L << 20), options.Cuda);
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--cuda-mib", "0"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--cuda-device", "-1"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--cuda", "--metal-output"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--cuda", "--draft-model", "other"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--cuda", "--remote", "local"]));
    }
}
