using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Reflection;
using HarmonyLib;
using VanillaTradingExpanded;
using Verse;
using VTEHub;

// Offline harness only. Calls the installed mod's Step and investor settlement
// methods, supplying controlled random draws and a sector index.
internal static class FormulaCheck
{
    private static readonly CultureInfo Invariant = CultureInfo.InvariantCulture;
    private static readonly Queue<float> ranges = new Queue<float>();
    private static readonly Queue<bool> chances = new Queue<bool>();
    private static float roll, normal, index;
    private static bool positive;

    private static void Main(string[] dirs)
    {
        AppDomain.CurrentDomain.AssemblyResolve += delegate(object sender, ResolveEventArgs e)
        {
            foreach (string dir in dirs)
            {
                string path = Path.Combine(dir, new AssemblyName(e.Name).Name + ".dll");
                if (File.Exists(path)) return Assembly.LoadFrom(path);
            }
            return null;
        };
        Run();
    }

    private static bool Range(ref float __result) { __result = ranges.Dequeue(); return false; }
    private static bool Chance(ref bool __result) { __result = chances.Dequeue(); return false; }
    private static bool Value(ref float __result) { __result = roll; return false; }
    private static bool Gaussian(ref float __result) { __result = normal; return false; }
    private static bool Bool(ref bool __result) { __result = positive; return false; }
    private static bool Index(ref float __result) { __result = index; return false; }

    private static void Patch(Harmony harmony, MethodBase target, string name)
    {
        var method = typeof(FormulaCheck).GetMethod(name, BindingFlags.Static | BindingFlags.NonPublic);
        harmony.Patch(target, new HarmonyMethod(method));
    }

    private static void Run()
    {
        var harmony = new Harmony("vte.offline.formulas");
        Patch(harmony, AccessTools.Method(typeof(Rand), "Range", new[] { typeof(float), typeof(float) }), "Range");
        Patch(harmony, AccessTools.Method(typeof(Rand), "Chance"), "Chance");
        Patch(harmony, AccessTools.Method(typeof(Rand), "Gaussian"), "Gaussian");
        Patch(harmony, AccessTools.PropertyGetter(typeof(Rand), "Value"), "Value");
        Patch(harmony, AccessTools.PropertyGetter(typeof(Rand), "Bool"), "Bool");
        Patch(harmony, AccessTools.Method(typeof(StockDynamicsComponent), "SectorIndex"), "Index");
        var step = AccessTools.Method(typeof(StockDynamicsComponent), "Step");
        var dynamics = new StockDynamicsComponent();
        VTEHubMod.Settings = new VTEHubSettings();
        using (var output = new StreamWriter("csharp-formulas.csv"))
        {
            output.WriteLine("seed,day,production_factor,demand_factor,demand_shock,cost_factor,normal,jump,sector_index,price_shock,price,anchor,variance,inventory,smoothed_profit,quarter_profit");
            for (int seed = 0; seed < 12; seed++)
            {
                var rng = new System.Random(seed);
                var company = new Company { currentValue = 100f };
                var state = new StockState { lastDay = 0, quarterId = 0, capacity = 30f, baseUnitPrice = 50f,
                    unitCost = 30f, fixedCost = 200f, initialCap = 12000f, shareCount = 120f,
                    prevClose = 100f, anchor = 100f, variance = 0.0004f, inventory = 150f, smoothedProfit = 400f };
                for (int day = 1; day <= 120; day++)
                {
                    roll = (float)rng.NextDouble();
                    float production = Uniform(rng, 0.85f, 1.15f);
                    float demand = Uniform(rng, 0.8f, 1.2f);
                    float shock = roll < 0.12f ? Uniform(rng, 0.2f, 0.6f)
                        : roll < 0.17f ? Uniform(rng, 1.3f, 1.8f) : Uniform(rng, 0.85f, 1.15f);
                    float cost = rng.NextDouble() < 0.04 ? Uniform(rng, 1.15f, 1.5f) : 1f;
                    normal = (float)(Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Sin(2 * Math.PI * rng.NextDouble()));
                    float jump = rng.NextDouble() < 0.01 ? Uniform(rng, 0.05f, 0.10f) * (rng.Next(2) == 0 ? -1f : 1f) : 0f;
                    positive = jump > 0;
                    index = Uniform(rng, 0.85f, 1.15f);
                    float external = Uniform(rng, -0.01f, 0.01f);
                    company.currentValue = state.prevClose * (1 + external);
                    ranges.Enqueue(production); ranges.Enqueue(shock); ranges.Enqueue(demand);
                    chances.Enqueue(cost != 1f);
                    if (cost != 1f) ranges.Enqueue(cost);
                    chances.Enqueue(jump != 0f);
                    if (jump != 0f) ranges.Enqueue(Math.Abs(jump));
                    step.Invoke(dynamics, new object[] { company, state, day });
                    if (ranges.Count != 0 || chances.Count != 0) throw new Exception("C# random draw sequence changed");
                    output.Write(seed.ToString(Invariant) + "," + day.ToString(Invariant));
                    foreach (float value in new[] { production, demand, shock, cost, normal, jump, index, external,
                        company.currentValue, state.anchor, state.variance, state.inventory, state.smoothedProfit, state.quarterProfit })
                        output.Write("," + value.ToString("R", Invariant));
                    output.WriteLine();
                }
            }
        }

        var investors = new AIInvestorComponent();
        const string stockA = "Company_0", stockB = "Company_1", stockC = "Company_10";
        investors.SettleDay(1, new List<InvestorQuote> { Quote(stockA, 100, 170), Quote(stockB, 100, 140), Quote(stockC, 100, 135) }, Directory.GetCurrentDirectory());
        investors.SettleDay(2, new List<InvestorQuote> { Quote(stockA, 135, 100), Quote(stockB, 80, 80), Quote(stockC, 75, 90) }, Directory.GetCurrentDirectory());
    }

    private static InvestorQuote Quote(string id, double price, double anchor)
    {
        return new InvestorQuote(id, price, anchor, 0, 0.02d, 150, 0);
    }

    private static float Uniform(System.Random rng, float min, float max)
    {
        return min + (float)rng.NextDouble() * (max - min);
    }
}
