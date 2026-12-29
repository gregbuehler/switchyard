using System.Diagnostics;
using static Switchyard.CudaDriver;

namespace Switchyard;

internal sealed unsafe partial class CudaBackend
{
    internal MoePipeline? Moe { get; private set; }

    public void InitializeMoe(MoeShape shape, int minimum, WeightMatrix output)
    {
        using var scope = Enter();
        Moe = new MoePipeline(this, shape);
        Moe.Allocate(minimum, output);
        WorkspaceBytes += Moe.ScratchBytes;
    }

    internal sealed class MoePipeline
    {
        private readonly CudaBackend gpu;
        public readonly MoeShape Shape;
        public int Minimum { get; private set; }
        public long Tokens, Bytes, Groups;
        public double CalibrationMs { get; private set; }

        private readonly int width, hidden, ranks, experts, heads, kvHeads;
        private readonly int[] counts, offsets, cursors, order;
        private readonly ExpertChoice[] choices;
        private readonly (WeightMatrix Gate, WeightMatrix Up, WeightMatrix Down)[] sources;

        // Device byte offsets. Dense attention and expert work use the
        // same region. We never keep full per-layer activation tensors.
        private readonly int residual, normalized, header, norm1, norm2, router, scores;
        private readonly int descriptors, tiles, slots, weights, packedX, packedW;
        private readonly int qkv, attended, projected, gateUp, outputs;
        private readonly int hX, hHeader, hNorm, hRouter, hScores, hKv, hPlan, hostBytes;
        public readonly int ScratchBytes;
        private ulong data, banks;
        private WeightMatrix? vocabulary;
        private bool borrowed;
        public bool SharesOutput => vocabulary != null;
        public long RestoredBytes;
        private nint staging, cpu, copy;
        private nint unpack, quant, multiply, normalize, score;
        private readonly nint[] ready = new nint[2], consumed = new nint[2];

        internal MoePipeline(CudaBackend gpu, MoeShape shape)
        {
            this.gpu = gpu;
            Shape = shape;
            (int n, width, hidden, heads, kvHeads, experts, ranks, _) = shape;
            counts = new int[experts];
            offsets = new int[experts];
            cursors = new int[experts];
            order = new int[experts];
            choices = new ExpertChoice[checked(n * ranks)];
            sources = new (WeightMatrix, WeightMatrix, WeightMatrix)[shape.BankExperts];

            int pos = 0;
            int Take(int bytes)
            {
                int off = pos;
                pos = checked((pos + bytes + 255) & ~255);
                return off;
            }
            checked
            {
                int xBytes = n * width * 4;
                int headBytes = (n + 2) * 128 * 4;
                int routerBytes = experts * width * 4;
                int scoreBytes = n * experts * 4;
                residual = Take(xBytes);
                normalized = Take(xBytes);
                header = Take(headBytes);
                norm1 = Take(width * 4);
                norm2 = Take(width * 4);
                router = Take(routerBytes);
                scores = Take(scoreBytes);
                descriptors = Take(experts * 24);
                tiles = Take(shape.Slots / 32 * 4);
                slots = Take(shape.Slots * 4);
                weights = Take(n * ranks * 4);
                int planBytes = pos - descriptors;
                // Each packet stores an 8 x 32 tile in Tensor Core fragment order.
                int maxX = Math.Max(shape.TileRows * Math.Max(width, hidden), n * shape.Query);
                int maxW = Math.Max(shape.BankExperts * width * 2 * hidden, width * shape.Query);
                packedX = Take(maxX / 256 * shape.PacketBytes);
                packedW = Take(maxW / 256 * shape.PacketBytes);
                int shared = pos;
                qkv = Take(n * (shape.Query + 2 * shape.Kv) * 4);
                attended = Take(n * heads * (128 + 130) * 4);
                projected = Take(xBytes);
                int attentionEnd = pos;
                pos = shared;
                gateUp = Take(shape.TileRows * 2 * hidden * 4);
                outputs = Take(n * ranks * width * 4);
                ScratchBytes = Math.Max(attentionEnd, pos);

                pos = 0;
                hX = Take(xBytes);
                hHeader = Take(headBytes);
                hNorm = Take(width * 8);
                hRouter = Take(routerBytes);
                hScores = Take(scoreBytes);
                hKv = Take(n * shape.Kv * 4);
                hPlan = Take(planBytes);
                hostBytes = pos;
            }
        }

        public void Allocate(int minimum, WeightMatrix output)
        {
            long bytes = 2L * Shape.BankBytes;
            Check(cuMemGetInfo_v2(out var available, out _));
            gpu.Budget = Math.Min(gpu.Budget, (long)available - ScratchBytes - (256L << 20));
            long extra = Shape.ExtraBytes(output.RawBytes.Length, gpu.Budget);
            if (gpu.Budget <= extra)
                throw new ArgumentException("Not enough free CUDA memory for MoE scratch. Reduce --cuda-moe-prefill.");
            gpu.Budget -= extra;
            Check(cuMemAlloc_v2(out data, (nuint)ScratchBytes));
            if (extra == 0)
                vocabulary = output;
            else
                Check(cuMemAlloc_v2(out banks, (nuint)bytes));
            Check(cuMemAllocHost_v2(out cpu, (nuint)hostBytes));
            Check(cuMemAllocHost_v2(out staging, (nuint)bytes));
            Check(cuStreamCreate(out copy, 1));
            for (int i = 0; i < 2; ++i)
            {
                Check(cuEventCreate(out ready[i], 2));
                Check(cuEventCreate(out consumed[i], 2));
            }
            bool half = Shape.HalfProducts;
            Check(cuModuleGetFunction(out unpack, gpu.module, half ? "moe_unpack_f16" : "moe_unpack"));
            Check(cuModuleGetFunction(out quant, gpu.module, half ? "moe_pack_f16" : "moe_quant"));
            Check(cuModuleGetFunction(out multiply, gpu.module, half ? "moe_gemm_f16" : "moe_gemm"));
            Check(cuModuleGetFunction(out normalize, gpu.module, "moe_norm"));
            Check(cuModuleGetFunction(out score, gpu.module, "moe_scores"));
            Minimum = minimum > 0 ? minimum : 32;
        }

        // Calibration happens before the model becomes visible to requests.
        public void Calibrate(Func<int> measure)
        {
            var start = Stopwatch.GetTimestamp();
            var saved = gpu.Stats;
            Minimum = measure();
            CalibrationMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            Tokens = Bytes = Groups = RestoredBytes = 0;
            gpu.launches = saved.Launches;
            gpu.uploads = saved.UploadedBytes;
            gpu.downloads = saved.DownloadedBytes;
            gpu.deviceAssignments = saved.DeviceAssignments;
            gpu.hostAssignments = saved.HostAssignments;
            gpu.attentionTokens = saved.AttentionTokens;
            gpu.flashTokens = saved.FlashTokens;
            gpu.tensorPrefillTokens = saved.TensorPrefillTokens;
            gpu.groupedAttentionTokens = saved.GroupedAttentionTokens;
            gpu.streamedBytes = saved.StreamedBytes;
            gpu.streamedExperts = saved.StreamedExperts;
            gpu.streamedAssignments = saved.StreamedAssignments;
            gpu.graphReplays = saved.GraphReplays;
            gpu.attentionGraphReplays = saved.AttentionGraphReplays;
            gpu.expertGraphReplays = saved.ExpertGraphReplays;
            Array.Clear(gpu.mirrors);
        }

        public void Drain()
        {
            Check(cuStreamSynchronize(copy));
            gpu.Finish();
            // The caller holds the GPU lock through this finally path,
            // including cancellation and calibration. Restore the same
            // address so captured decode graphs can never see staged data.
            if (borrowed)
            {
                int bytes = checked(2 * Shape.BankBytes);
                vocabulary!.RawBytes[..bytes].CopyTo(new Span<byte>((void*)staging, bytes));
                Check(cuMemcpyHtoDAsync_v2(vocabulary.Address, staging, (nuint)bytes, gpu.stream));
                gpu.Finish();
                borrowed = false;
                Interlocked.Add(ref gpu.uploads, bytes);
                Interlocked.Add(ref RestoredBytes, bytes);
            }
        }

        public void Release()
        {
            if (copy != 0)
            {
                cuStreamSynchronize(copy);
                cuStreamDestroy_v2(copy);
            }
            foreach (var e in ready.Concat(consumed))
                if (e != 0) cuEventDestroy_v2(e);
            if (data != 0) cuMemFree_v2(data);
            if (banks != 0) cuMemFree_v2(banks);
            if (cpu != 0) cuMemFreeHost(cpu);
            if (staging != 0) cuMemFreeHost(staging);
        }

        private ulong D(int offset) => data + (uint)offset;
        private Span<T> H<T>(int offset, int count) where T : unmanaged
        {
            if (offset < 0 || count < 0 || (long)offset + (long)sizeof(T) * count > hostBytes)
                throw new ArgumentException("Invalid MoE host buffer range.");
            return new((void*)(cpu + offset), count);
        }
        private void Upload(int dst, int src, int size)
        {
            Check(cuMemcpyHtoDAsync_v2(D(dst), cpu + src, (nuint)size, gpu.stream));
            Interlocked.Add(ref gpu.uploads, size);
        }
        private void Download(int dst, ulong src, int size)
        {
            Check(cuMemcpyDtoHAsync_v2(cpu + dst, src, (nuint)size, gpu.stream));
            Interlocked.Add(ref gpu.downloads, size);
        }
        private void Run(nint fn, int x, int y, int z, int threads, void** args)
        {
            Check(cuLaunchKernel(fn, (uint)x, (uint)y, (uint)z, (uint)threads, 1, 1, 0, gpu.stream, args, null));
            Interlocked.Increment(ref gpu.launches);
        }

        public void Input(int t, ReadOnlySpan<float> x, ReadOnlySpan<float> rotation)
        {
            x.CopyTo(H<float>(hX + t * width * 4, width));
            rotation.CopyTo(H<float>(hHeader + (t + 2) * 512, 128));
        }

        public void Begin(int n)
        {
            if (vocabulary != null && (vocabulary.Device != gpu || vocabulary.Address == 0))
                throw new InvalidOperationException("CUDA prefill requires a resident vocabulary buffer.");
            Upload(residual, hX, n * width * 4);
            Upload(header + 1024, hHeader + 1024, n * 512);
        }

        public void End(int n, Span<float> last)
        {
            Download(hX, D(residual + (n - 1) * width * 4), width * 4);
            gpu.Finish();
            H<float>(hX, width).CopyTo(last);
            Interlocked.Add(ref Tokens, n);
        }

        private void Norm(int n, ulong add, ulong factors, ulong output, ulong norm, float epsilon, float scale)
        {
            ulong x = D(residual);
            int d = width, k = ranks;
            void** args = stackalloc void*[9] { &x, &add, &factors, &output, &norm, &d, &k, &epsilon, &scale };
            Run(normalize, n, 1, 1, 256, args);
        }

        private void Quant(ulong src, ulong ids, int d, int count, int mode)
        {
            ulong x = D(packedX);
            int k = ranks;
            void** args = stackalloc void*[7] { &x, &src, &ids, &d, &count, &k, &mode };
            // Pack a whole 32-row tile, including the masked tail. INT8
            // needs a warp for the row maximum, FP16 only four lanes.
            Run(quant, (count + 31) / 32 * (Shape.HalfProducts ? 1 : 8), d / 32, 1, 128, args);
        }

        private void Unpack(ulong dense, ulong table, int d, int rows, int mode, int count)
        {
            ulong w = D(packedW);
            void** args = stackalloc void*[6] { &w, &dense, &table, &d, &rows, &mode };
            Run(unpack, (rows + 31) / 32, d / 32, count, 128, args);
        }

        private void Gemm(ulong output, ulong tileIds, ulong slotIds, int d, int rows, int count)
        {
            ulong x = D(packedX), w = D(packedW);
            void** args = stackalloc void*[8] { &x, &w, &output, &tileIds, &slotIds, &d, &rows, &count };
            Run(multiply, (rows + 127) / 128, (count + 31) / 32, 1, 128, args);
        }

        private void Dense(WeightMatrix matrix, int n, int dst)
        {
            Unpack(matrix.Address, 0, matrix.Columns, matrix.Rows, 0, 1);
            Gemm(D(dst), 0, 0, matrix.Columns, matrix.Rows, n);
        }

        public void Attention(int layer, int first, int n, float epsilon, float scale, float[] qNorm, float[] kNorm,
            float[] attnNorm, float[] ffnNorm, WeightMatrix q, WeightMatrix k, WeightMatrix v,
            WeightMatrix o, WeightMatrix routing)
        {
            qNorm.CopyTo(H<float>(hHeader, 128));
            kNorm.CopyTo(H<float>(hHeader + 512, 128));
            attnNorm.CopyTo(H<float>(hNorm, width));
            ffnNorm.CopyTo(H<float>(hNorm + width * 4, width));
            routing.RawBytes.CopyTo(H<byte>(hRouter, routing.RawBytes.Length));
            Upload(header, hHeader, 1024);
            Upload(norm1, hNorm, width * 4);
            Upload(norm2, hNorm + width * 4, width * 4);
            Upload(router, hRouter, routing.RawBytes.Length);
            Norm(n, 0, 0, D(normalized), D(norm1), epsilon, scale);
            Quant(D(normalized), 0, width, n, 0);
            Dense(q, n, qkv);
            Dense(k, n, qkv + 4 * n * Shape.Query);
            Dense(v, n, qkv + 4 * n * (Shape.Query + Shape.Kv));

            ulong query = D(qkv), parameters = D(header), history = gpu.History(layer), result = D(attended);
            int h = heads, kh = kvHeads, d = 128, parts = 1;
            void** prepare = stackalloc void*[9] { &query, &parameters, &history, &first, &n, &h, &kh, &d, &epsilon };
            Run(gpu.prepareHeads, h + kh, n, 1, 32, prepare);
            void** split = stackalloc void*[7] { &query, &history, &result, &first, &h, &kh, &n };
            Run(gpu.tensorSplit, (n * h / kh + 15) / 16, kh, parts, 32, split);
            void** merge = stackalloc void*[2] { &result, &parts };
            Run(gpu.tensorMerge, n * h, 1, 1, 128, merge);
            Interlocked.Add(ref gpu.tensorPrefillTokens, n);
            Interlocked.Add(ref gpu.attentionTokens, n);
            Quant(result, 0, Shape.Query, n, 0);
            Dense(o, n, projected);
            Norm(n, D(projected), 0, D(normalized), D(norm2), epsilon, scale);

            ulong x = D(normalized), r = D(router), dst = D(scores);
            int cols = width, e = experts;
            void** args = stackalloc void*[6] { &x, &r, &dst, &cols, &n, &e };
            Run(score, (e + 3) / 4, (n + 7) / 8, 1, 128, args);
            Download(hScores, dst, n * experts * 4);
            Download(hKv, history + (ulong)first * (uint)Shape.Kv * 4, n * Shape.Kv * 4);
            gpu.Finish();
        }

        public void Route(int layer, int first, int n, CpuWorkers workers, RouteObserver? observe)
        {
            int parts = Math.Min(workers.Count, Math.Max(1, n / 64));
            void Rank(int part)
            {
                var input = H<float>(hScores, n * experts);
                for (int t = part * n / parts; t < (part + 1) * n / parts; ++t)
                    ExpertRouting.Select(input.Slice(t * experts, experts), choices.AsSpan(t * ranks, ranks));
            }
            if (parts == 1)
                Rank(0);
            else
                workers.Run(part => { if (part < parts) Rank(part); });

            // Preserve observation order and stable token order per expert.
            Array.Clear(counts);
            var factors = H<float>(hPlan + weights - descriptors, n * ranks);
            for (int t = 0; t < n; ++t)
            {
                var selected = choices.AsSpan(t * ranks, ranks);
                observe?.Invoke(layer, first + t, selected);
                for (int i = 0; i < ranks; ++i)
                {
                    counts[selected[i].Id]++;
                    factors[t * ranks + i] = selected[i].Weight;
                }
            }
        }

        public void CommitHistory(int first, int n, KvHistory cache) =>
            cache.CommitHalf(first, n, Shape.Kv, H<Half>(hKv, n * Shape.Kv * 2));

        public void Experts(int n, float scale, CpuWorkers workers, CancellationToken cancellation,
            Func<int, (WeightMatrix Gate, WeightMatrix Up, WeightMatrix Down)> get)
        {
            var ids = H<int>(hPlan + slots - descriptors, Shape.Slots);
            var map = H<int>(hPlan + tiles - descriptors, Shape.Slots / 32);
            int active = 0, total = 0;
            for (int id = 0; id < experts; ++id)
            {
                if (counts[id] == 0) continue;
                int size = (counts[id] + 31) & ~31;
                offsets[id] = cursors[id] = total;
                ids.Slice(total + counts[id], size - counts[id]).Fill(-1);
                map.Slice(total / 32, size / 32).Fill(active % Shape.BankExperts);
                order[active++] = id;
                total += size;
            }
            for (int i = 0; i < n * ranks; ++i)
                ids[cursors[choices[i].Id]++] = i;
            Upload(tiles, hPlan + tiles - descriptors, total / 32 * 4);
            Upload(slots, hPlan + slots - descriptors, total * 4);
            Upload(weights, hPlan + weights - descriptors, n * ranks * 4);

            for (int begin = 0; begin < active; begin += Shape.BankExperts)
            {
                cancellation.ThrowIfCancellationRequested();
                int bank = (begin / Shape.BankExperts) % 2;
                int count = Math.Min(active - begin, Shape.BankExperts);
                int start = offsets[order[begin]];
                int limit = begin + count == active ? total : offsets[order[begin + count]];
                int pending = 0, streamed = 0;
                ulong baseAddress = (vocabulary?.Address ?? banks) + (uint)(bank * Shape.BankBytes);
                var table = H<ulong>(hPlan + begin * 24, count * 3);
                for (int i = 0; i < count; ++i)
                {
                    int id = order[begin + i];
                    var e = get(id);
                    if (e.Gate.Device == null)
                    {
                        ulong target = baseAddress + (uint)(pending * 3 * Shape.MatrixBytes);
                        table[i * 3] = target;
                        table[i * 3 + 1] = target + (uint)Shape.MatrixBytes;
                        table[i * 3 + 2] = target + (uint)(2 * Shape.MatrixBytes);
                        sources[pending++] = e;
                        streamed += counts[id];
                    }
                    else
                    {
                        table[i * 3] = e.Gate.Address;
                        table[i * 3 + 1] = e.Up.Address;
                        table[i * 3 + 2] = e.Down.Address;
                    }
                }

                // Host bytes can be repacked once DMA is done. Device bytes
                // remain live through the down-weight unpack on the main stream.
                if (pending > 0)
                {
                    Check(cuEventSynchronize(ready[bank]));
                    nint src = staging + bank * Shape.BankBytes;
                    int matrixSize = Shape.MatrixBytes;
                    workers.Run(worker =>
                    {
                        for (int i = worker; i < pending * 3; i += workers.Count)
                        {
                            var e = sources[i / 3];
                            var m = (i % 3) switch { 0 => e.Gate, 1 => e.Up, _ => e.Down };
                            m.RawBytes.CopyTo(new Span<byte>((void*)(src + i * matrixSize), matrixSize));
                        }
                    });
                    int size = pending * 3 * matrixSize;
                    Check(cuStreamWaitEvent(copy, consumed[bank], 0));
                    borrowed = vocabulary != null;
                    Check(cuMemcpyHtoDAsync_v2(baseAddress, src, (nuint)size, copy));
                    Check(cuEventRecord(ready[bank], copy));
                    Interlocked.Add(ref Bytes, size);
                    Interlocked.Add(ref gpu.uploads, size);
                    Interlocked.Add(ref gpu.streamedExperts, pending);
                    Interlocked.Add(ref gpu.streamedAssignments, streamed);
                    Interlocked.Add(ref gpu.streamedBytes, size);
                }
                Upload(descriptors + begin * 24, hPlan + begin * 24, count * 24);
                ulong job = D(descriptors + begin * 24);
                for (int row = start; row < limit; row += Shape.TileRows)
                {
                    int batch = Math.Min(Shape.TileRows, limit - row);
                    ulong assignment = D(slots + row * 4);
                    ulong tile = D(tiles + row / 32 * 4);
                    Quant(D(normalized), assignment, width, batch, 1);
                    if (row == start && pending > 0)
                        Check(cuStreamWaitEvent(gpu.stream, ready[bank], 0));
                    Unpack(0, job, width, hidden * 2, 1, count);
                    Gemm(D(gateUp), tile, 0, width, hidden * 2, batch);
                    Quant(D(gateUp), 0, hidden, batch, 2);
                    Unpack(0, job, hidden, width, 2, count);
                    if (row + batch == limit)
                        Check(cuEventRecord(consumed[bank], gpu.stream));
                    Gemm(D(outputs), tile, assignment, hidden, width, batch);
                }
                Interlocked.Increment(ref Groups);
            }
            Norm(n, D(outputs), D(weights), 0, 0, 0, scale);
            gpu.Routed(n * ranks, n * ranks);
        }
    }
}
