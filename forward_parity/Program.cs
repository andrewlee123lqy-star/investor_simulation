using System.Text.Json;

// Cross-language parity harness for Stage-3 model_export.json.
// Reads the same files as the Python runtime and uses float32 math for every
// linear layer and activation, mirroring the planned C# implementation.
internal static class Program
{
    private static int Main(string[] args)
    {
        string root = args.Length > 0
            ? Path.GetFullPath(args[0])
            : Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "../../../../"));
        string artifacts = args.Length > 1
            ? Path.GetFullPath(args[1])
            : Path.Combine(root, "artifacts");
        string manifestPath = Path.Combine(artifacts, "models", "manifest.json");
        using JsonDocument manifest = JsonDocument.Parse(File.ReadAllText(manifestPath));
        string vectorsPath = Path.Combine(root, manifest.RootElement.GetProperty("forward_vectors").GetString()!);
        using JsonDocument vectorDoc = JsonDocument.Parse(File.ReadAllText(vectorsPath));
        double tolerance = vectorDoc.RootElement.GetProperty("tolerance").GetDouble();
        var cases = vectorDoc.RootElement.GetProperty("cases").EnumerateArray()
            .Select(x => x.Clone()).ToList();
        double globalMax = 0.0;
        bool failed = false;
        var results = new List<Dictionary<string, object>>();
        foreach (JsonElement entry in manifest.RootElement.GetProperty("models").EnumerateArray())
        {
            string modelId = entry.GetProperty("model_id").GetString()!;
            string path = Path.Combine(root, entry.GetProperty("path").GetString()!);
            using JsonDocument model = JsonDocument.Parse(File.ReadAllText(path));
            var modelCases = cases.Where(c => c.GetProperty("model_id").GetString() == modelId).ToList();
            if (modelCases.Count == 0)
            {
                Console.WriteLine($"{modelId}: no test vectors");
                failed = true;
                continue;
            }
            double maxDiff = 0.0;
            foreach (JsonElement testCase in modelCases)
            {
                float[] input = testCase.GetProperty("input").EnumerateArray().Select(x => (float)x.GetDouble()).ToArray();
                float expected = (float)testCase.GetProperty("expected").GetDouble();
                float actual = Forward(model.RootElement, input);
                maxDiff = Math.Max(maxDiff, Math.Abs(actual - expected));
            }
            globalMax = Math.Max(globalMax, maxDiff);
            bool pass = maxDiff <= tolerance;
            failed |= !pass;
            results.Add(new Dictionary<string, object>
            {
                ["model_id"] = modelId,
                ["cases"] = modelCases.Count,
                ["max_abs_diff"] = maxDiff,
                ["tolerance"] = tolerance,
                ["passed"] = pass,
            });
            Console.WriteLine($"{modelId}: cases={modelCases.Count} max_abs_diff={maxDiff:E3} tolerance={tolerance:E1} {(pass ? "PASS" : "FAIL")}");
        }
        Console.WriteLine($"overall max_abs_diff={globalMax:E3}");
        var summary = new Dictionary<string, object>
        {
            ["created_at"] = DateTimeOffset.Now.ToString("yyyy-MM-ddTHH:mm:sszzz"),
            ["runtime"] = System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription,
            ["overall_max_abs_diff"] = globalMax,
            ["tolerance"] = tolerance,
            ["passed"] = !failed,
            ["models"] = results,
        };
        File.WriteAllText(Path.Combine(artifacts, "forward_parity_result.json"),
            JsonSerializer.Serialize(summary, new JsonSerializerOptions { WriteIndented = true }));
        return failed ? 1 : 0;
    }

    private static float[] Normalize(JsonElement model, float[] raw)
    {
        JsonElement pre = model.GetProperty("preprocessing");
        var zero = pre.GetProperty("zero_channels").EnumerateArray().Select(x => x.GetInt32()).ToHashSet();
        float[] mean = pre.GetProperty("mean").EnumerateArray().Select(x => (float)x.GetDouble()).ToArray();
        float[] std = pre.GetProperty("std").EnumerateArray().Select(x => (float)x.GetDouble()).ToArray();
        if (raw.Length != mean.Length || raw.Length != std.Length)
            throw new InvalidOperationException("Feature width mismatch");
        float[] result = new float[raw.Length];
        for (int i = 0; i < raw.Length; i++)
        {
            float value = zero.Contains(i) ? 0f : raw[i];
            result[i] = (value - mean[i]) / std[i];
        }
        return result;
    }

    private static float Forward(JsonElement model, float[] raw)
    {
        float[] values = Normalize(model, raw);
        foreach (JsonElement layer in model.GetProperty("layers").EnumerateArray())
        {
            int inFeatures = layer.GetProperty("in_features").GetInt32();
            int outFeatures = layer.GetProperty("out_features").GetInt32();
            float[,] weights = new float[inFeatures, outFeatures];
            int row = 0;
            foreach (JsonElement weightRow in layer.GetProperty("weights").EnumerateArray())
            {
                int col = 0;
                foreach (JsonElement weight in weightRow.EnumerateArray())
                {
                    weights[row, col] = (float)weight.GetDouble();
                    col++;
                }
                row++;
            }
            float[] bias = layer.GetProperty("bias").EnumerateArray().Select(x => (float)x.GetDouble()).ToArray();
            string activation = layer.GetProperty("activation").GetString()!;
            float[] next = new float[outFeatures];
            for (int j = 0; j < outFeatures; j++)
            {
                float total = bias[j];
                for (int i = 0; i < inFeatures; i++)
                    total += values[i] * weights[i, j];
                next[j] = activation switch
                {
                    "tanh" => MathF.Tanh(total),
                    "relu" => MathF.Max(0f, total),
                    "sigmoid" => 1f / (1f + MathF.Exp(-Math.Clamp(total, -40f, 40f))),
                    "linear" => total,
                    _ => throw new InvalidOperationException("Unsupported activation " + activation),
                };
            }
            values = next;
        }
        if (values.Length != 1)
            throw new InvalidOperationException("Expected one output");
        return values[0];
    }
}
