namespace Switchyard;

internal sealed partial class CpuMatVec
{
    // Experts selected for one position share a single immutable activation.
    // Projection destinations and SIMD packs remain private to each assignment.
    internal CpuMatVec(CpuMatVec shared)
    {
        options = shared.options;
        team = shared.team;
        process = Process;
        codes = shared.codes;
        scales = shared.scales;
        sums = shared.sums;
    }

    internal void PrepareExpert(float[] values, Projection gate, Projection up, bool firstForToken)
    {
        // All experts in a layer are slices of the same two GGUF tensors.
        // Finish writing the shared activation before dispatching any workers.
        if (firstForToken)
        {
            Prepare(values, gate, up);
            return;
        }
        if (gate.Matrix.Columns != values.Length || up.Matrix.Columns != values.Length ||
            gate.Matrix.Rows != gate.Output.Length || up.Matrix.Rows != up.Output.Length)
            throw new ArgumentException("Invalid expert dimensions.");
        input = values;
        group[0] = gate;
        group[1] = up;
        count = 2;
        quantized = options.Quantize && (gate.Matrix.Packed || up.Matrix.Packed);
    }

    // A tile belongs to one expert. Its workers use ProcessRows directly,
    // so neither projection needs a nested CpuWorkers dispatch.
    internal static void BindExpertBatch(CpuMatVec[] inputs, int length)
    {
        if (length == 1)
            inputs[0].batch = null;
        else
            PrepareBatch(inputs, length);
    }

    internal void ExpertRows(int projection, int first, int end) => ProcessRows(projection, first, end);
}
