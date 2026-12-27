namespace Switchyard;

// Optional CPU sampling stream for comparisons with std::mt19937 and
// generate_canonical<double, 53> on the reference llama.cpp build.
internal sealed class Mt19937
{
    private const int Size = 624;
    private readonly uint[] words = new uint[Size];
    private int index = Size;

    public Mt19937(int seed)
    {
        words[0] = unchecked((uint)seed);
        for (var i = 1; i < Size; i++)
        {
            var last = words[i - 1];
            words[i] = unchecked(1812433253u * (last ^ (last >> 30)) + (uint)i);
        }
    }

    private uint Next()
    {
        if (index == Size)
        {
            for (var i = 0; i < Size; i++)
            {
                var pair = (words[i] & 0x80000000u) | (words[(i + 1) % Size] & 0x7fffffffu);
                words[i] = words[(i + 397) % Size] ^ (pair >> 1) ^ ((pair & 1) != 0 ? 0x9908b0dfu : 0u);
            }
            index = 0;
        }
        var x = words[index++];
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c5680u;
        x ^= (x << 15) & 0xefc60000u;
        return x ^ (x >> 18);
    }

    public double NextDouble()
    {
        const double range = 4294967296.0;
        var value = (Next() + Next() * range) / (range * range);
        return Math.Min(value, Math.BitDecrement(1.0));
    }
}
